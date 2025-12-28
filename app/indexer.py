"""
向量索引模块
支持 FAISS 向量索引 + BM25 关键词索引
"""
import json
import pickle
import numpy as np
import faiss
import jieba
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import INDEX_DIR, EMBEDDING_MODEL


@dataclass
class IndexedChunk:
    """已索引的文本块"""
    chunk_id: str
    document_id: str
    content: str
    page: Optional[int]
    chunk_index: int


class EmbeddingModel:
    """Embedding模型封装"""
    
    _instance: Optional["EmbeddingModel"] = None
    
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"正在加载Embedding模型: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Embedding模型加载完成，维度: {self.dimension}")
    
    @classmethod
    def get_instance(cls) -> "EmbeddingModel":
        """获取单例"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def encode(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """编码文本为向量"""
        return self.model.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 归一化，便于使用内积计算相似度
        )


class HybridIndexer:
    """混合索引器（向量 + BM25）"""
    
    def __init__(self, index_name: str = "default"):
        self.index_name = index_name
        self.index_dir = INDEX_DIR / index_name
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        # 文件路径
        self.faiss_path = self.index_dir / "faiss.index"
        self.bm25_path = self.index_dir / "bm25.pkl"
        self.chunks_path = self.index_dir / "chunks.json"
        
        # 索引数据
        self.chunks: List[IndexedChunk] = []
        self.faiss_index: Optional[faiss.Index] = None
        self.bm25: Optional[BM25Okapi] = None
        
        # Embedding模型
        self.embedding_model = EmbeddingModel.get_instance()
        
        # 尝试加载已有索引
        self._load_index()
    
    def _load_index(self):
        """加载已有索引"""
        if self.chunks_path.exists():
            with open(self.chunks_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.chunks = [IndexedChunk(**c) for c in data]
        
        if self.faiss_path.exists():
            self.faiss_index = faiss.read_index(str(self.faiss_path))
        
        if self.bm25_path.exists():
            with open(self.bm25_path, 'rb') as f:
                self.bm25 = pickle.load(f)
    
    def _save_index(self):
        """保存索引"""
        # 保存chunks元数据
        with open(self.chunks_path, 'w', encoding='utf-8') as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False, indent=2)
        
        # 保存FAISS索引
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(self.faiss_path))
        
        # 保存BM25索引
        if self.bm25 is not None:
            with open(self.bm25_path, 'wb') as f:
                pickle.dump(self.bm25, f)
    
    def add_chunks(
        self,
        chunks: List[IndexedChunk],
        save: bool = True
    ):
        """添加文本块到索引"""
        if not chunks:
            return
        
        # 提取文本内容
        texts = [c.content for c in chunks]
        
        # 生成向量
        embeddings = self.embedding_model.encode(texts, show_progress=True)
        
        # 更新FAISS索引
        if self.faiss_index is None:
            # 使用内积（因为向量已归一化，内积等于余弦相似度）
            self.faiss_index = faiss.IndexFlatIP(self.embedding_model.dimension)
        
        self.faiss_index.add(embeddings.astype(np.float32))
        
        # 更新chunks列表
        self.chunks.extend(chunks)
        
        # 重建BM25索引（需要全量重建）
        self._rebuild_bm25()
        
        if save:
            self._save_index()
    
    def _rebuild_bm25(self):
        """重建BM25索引"""
        if not self.chunks:
            self.bm25 = None
            return
        
        # 对所有文本进行分词
        tokenized_corpus = [
            list(jieba.cut(c.content))
            for c in self.chunks
        ]
        
        self.bm25 = BM25Okapi(tokenized_corpus)
    
    def remove_document(self, document_id: str, save: bool = True):
        """删除某个文档的所有索引"""
        # 找到要删除的索引位置
        indices_to_remove = [
            i for i, c in enumerate(self.chunks)
            if c.document_id == document_id
        ]
        
        if not indices_to_remove:
            return
        
        # 删除chunks
        self.chunks = [
            c for c in self.chunks
            if c.document_id != document_id
        ]
        
        # 重建索引（FAISS不支持删除，需要重建）
        if self.chunks:
            texts = [c.content for c in self.chunks]
            embeddings = self.embedding_model.encode(texts, show_progress=False)
            
            self.faiss_index = faiss.IndexFlatIP(self.embedding_model.dimension)
            self.faiss_index.add(embeddings.astype(np.float32))
            
            self._rebuild_bm25()
        else:
            self.faiss_index = None
            self.bm25 = None
        
        if save:
            self._save_index()
    
    def search_vector(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[IndexedChunk, float]]:
        """向量搜索"""
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            return []
        
        # 编码查询
        query_vec = self.embedding_model.encode([query])
        
        # 搜索
        scores, indices = self.faiss_index.search(
            query_vec.astype(np.float32),
            min(top_k, self.faiss_index.ntotal)
        )
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def search_bm25(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[IndexedChunk, float]]:
        """BM25关键词搜索"""
        if self.bm25 is None or not self.chunks:
            return []
        
        # 对查询分词
        query_tokens = list(jieba.cut(query))
        
        # 计算BM25分数
        scores = self.bm25.get_scores(query_tokens)
        
        # 获取top_k结果
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.chunks[idx], float(scores[idx])))
        
        return results
    
    @property
    def chunk_count(self) -> int:
        """获取索引的chunk数量"""
        return len(self.chunks)
    
    def get_document_chunks(self, document_id: str) -> List[IndexedChunk]:
        """获取某个文档的所有chunks"""
        return [c for c in self.chunks if c.document_id == document_id]


# 全局索引器实例
_indexer: Optional[HybridIndexer] = None


def get_indexer() -> HybridIndexer:
    """获取索引器单例"""
    global _indexer
    if _indexer is None:
        _indexer = HybridIndexer()
    return _indexer

