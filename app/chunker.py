"""
文本分块模块
将长文本切分为适合检索的小块
"""
import re
import jieba
from typing import List, Optional
from dataclasses import dataclass
from config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class TextChunk:
    """文本块"""
    content: str
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int


class TextChunker:
    """文本分块器"""
    
    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # 分隔符优先级（从高到低）
        self.separators = [
            "\n\n\n",   # 多空行
            "\n\n",      # 段落
            "\n",        # 换行
            "。",        # 中文句号
            "！",        # 中文感叹号
            "？",        # 中文问号
            ".",         # 英文句号
            "!",         # 英文感叹号
            "?",         # 英文问号
            "；",        # 中文分号
            ";",         # 英文分号
            "，",        # 中文逗号
            ",",         # 英文逗号
            " ",         # 空格
        ]
    
    def chunk_text(
        self,
        text: str,
        page: Optional[int] = None
    ) -> List[TextChunk]:
        """将文本切分为块"""
        if not text.strip():
            return []
        
        # 清理文本
        text = self._clean_text(text)
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # 计算本次块的结束位置
            end = start + self.chunk_size
            
            if end >= len(text):
                # 最后一块
                chunk_text = text[start:].strip()
                if chunk_text:
                    chunks.append(TextChunk(
                        content=chunk_text,
                        page=page,
                        chunk_index=chunk_index,
                        char_start=start,
                        char_end=len(text)
                    ))
                break
            
            # 在chunk_size范围内找最佳分割点
            best_split = self._find_best_split(text, start, end)
            
            chunk_text = text[start:best_split].strip()
            if chunk_text:
                chunks.append(TextChunk(
                    content=chunk_text,
                    page=page,
                    chunk_index=chunk_index,
                    char_start=start,
                    char_end=best_split
                ))
                chunk_index += 1
            
            # 下一块的起始位置（考虑重叠）
            start = max(start + 1, best_split - self.chunk_overlap)
        
        return chunks
    
    def chunk_pages(
        self,
        pages: List[dict]  # [{"page_num": 1, "content": "..."}]
    ) -> List[TextChunk]:
        """按页切分文本，保留页码信息"""
        all_chunks = []
        global_index = 0
        
        for page_info in pages:
            page_num = page_info.get("page_num")
            content = page_info.get("content", "")
            
            page_chunks = self.chunk_text(content, page=page_num)
            
            # 更新全局索引
            for chunk in page_chunks:
                chunk.chunk_index = global_index
                global_index += 1
                all_chunks.append(chunk)
        
        return all_chunks
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 替换多个空白为单个空格
        text = re.sub(r'[ \t]+', ' ', text)
        # 替换多个换行为两个换行
        text = re.sub(r'\n{3,}', '\n\n', text)
        # 去除首尾空白
        text = text.strip()
        return text
    
    def _find_best_split(self, text: str, start: int, end: int) -> int:
        """在指定范围内找最佳分割点"""
        # 搜索范围：从end向前搜索
        search_start = max(start + self.chunk_size // 2, start)
        search_text = text[search_start:end]
        
        # 按优先级查找分隔符
        for sep in self.separators:
            # 从后向前找分隔符
            idx = search_text.rfind(sep)
            if idx != -1:
                return search_start + idx + len(sep)
        
        # 没找到合适的分隔符，直接在end处切分
        return end
    
    def estimate_chunk_count(self, text: str) -> int:
        """估算文本会产生多少个块"""
        if not text:
            return 0
        
        text_len = len(text)
        effective_chunk = self.chunk_size - self.chunk_overlap
        
        if effective_chunk <= 0:
            return 1
        
        return max(1, (text_len + effective_chunk - 1) // effective_chunk)

