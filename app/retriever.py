"""
混合检索模块
结合向量检索和BM25检索，实现更精准的文档检索
"""
from typing import List, Optional, Set
from dataclasses import dataclass

from config import RETRIEVAL_TOP_K, HYBRID_ALPHA, HYBRID_BETA
from app.indexer import get_indexer, IndexedChunk


@dataclass
class RetrievalResult:
    """检索结果"""
    chunk: IndexedChunk
    score: float
    vector_score: float
    bm25_score: float


class HybridRetriever:
    """混合检索器"""
    
    def __init__(
        self,
        alpha: float = HYBRID_ALPHA,
        beta: float = HYBRID_BETA
    ):
        """
        Args:
            alpha: 向量分数权重
            beta: BM25分数权重
        """
        self.alpha = alpha
        self.beta = beta
        self.indexer = get_indexer()
    
    def retrieve(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        document_ids: Optional[List[str]] = None
    ) -> List[RetrievalResult]:
        """
        混合检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            document_ids: 限定搜索的文档ID列表（可选）
        
        Returns:
            检索结果列表，按分数降序排列
        """
        # 分别进行向量检索和BM25检索
        # 获取更多候选，然后融合
        candidate_k = top_k * 3
        
        vector_results = self.indexer.search_vector(query, candidate_k)
        bm25_results = self.indexer.search_bm25(query, candidate_k)
        
        # 归一化分数
        vector_scores = self._normalize_scores(
            {r[0].chunk_id: r[1] for r in vector_results}
        )
        bm25_scores = self._normalize_scores(
            {r[0].chunk_id: r[1] for r in bm25_results}
        )
        
        # 融合分数
        all_chunk_ids = set(vector_scores.keys()) | set(bm25_scores.keys())
        
        # 构建chunk_id到chunk的映射
        chunk_map = {}
        for chunk, _ in vector_results:
            chunk_map[chunk.chunk_id] = chunk
        for chunk, _ in bm25_results:
            chunk_map[chunk.chunk_id] = chunk
        
        # 计算融合分数
        fused_results = []
        for chunk_id in all_chunk_ids:
            chunk = chunk_map[chunk_id]
            
            # 如果指定了文档ID过滤
            if document_ids and chunk.document_id not in document_ids:
                continue
            
            v_score = vector_scores.get(chunk_id, 0.0)
            b_score = bm25_scores.get(chunk_id, 0.0)
            
            # 加权融合
            fused_score = self.alpha * v_score + self.beta * b_score
            
            fused_results.append(RetrievalResult(
                chunk=chunk,
                score=fused_score,
                vector_score=v_score,
                bm25_score=b_score
            ))
        
        # 按融合分数排序
        fused_results.sort(key=lambda x: x.score, reverse=True)
        
        return fused_results[:top_k]
    
    def retrieve_vector_only(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        document_ids: Optional[List[str]] = None
    ) -> List[RetrievalResult]:
        """仅使用向量检索"""
        results = self.indexer.search_vector(query, top_k * 2)
        
        output = []
        for chunk, score in results:
            if document_ids and chunk.document_id not in document_ids:
                continue
            
            output.append(RetrievalResult(
                chunk=chunk,
                score=score,
                vector_score=score,
                bm25_score=0.0
            ))
        
        return output[:top_k]
    
    def retrieve_bm25_only(
        self,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
        document_ids: Optional[List[str]] = None
    ) -> List[RetrievalResult]:
        """仅使用BM25检索"""
        results = self.indexer.search_bm25(query, top_k * 2)
        
        output = []
        for chunk, score in results:
            if document_ids and chunk.document_id not in document_ids:
                continue
            
            output.append(RetrievalResult(
                chunk=chunk,
                score=score,
                vector_score=0.0,
                bm25_score=score
            ))
        
        return output[:top_k]
    
    def _normalize_scores(self, scores: dict) -> dict:
        """将分数归一化到0-1范围"""
        if not scores:
            return {}
        
        values = list(scores.values())
        min_score = min(values)
        max_score = max(values)
        
        if max_score == min_score:
            return {k: 1.0 for k in scores}
        
        return {
            k: (v - min_score) / (max_score - min_score)
            for k, v in scores.items()
        }


# 全局检索器实例
_retriever: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    """获取检索器单例"""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever

