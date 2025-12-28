"""
数据模型定义
"""
from enum import Enum
from typing import List, Optional
from datetime import datetime
from pydantic import BaseModel, Field


class ReadingStatus(str, Enum):
    """阅读状态枚举"""
    UNREAD = "unread"          # 未读
    READING = "reading"        # 正在读
    FINISHED = "finished"      # 已读完
    ARCHIVED = "archived"      # 归档


class IndexStatus(str, Enum):
    """索引状态枚举"""
    PENDING = "pending"        # 等待处理
    INDEXING = "indexing"      # 正在索引
    READY = "ready"            # 就绪
    FAILED = "failed"          # 失败


# ============ 请求模型 ============

class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    id: str
    filename: str
    message: str


class DocumentUpdateRequest(BaseModel):
    """文档更新请求"""
    reading_status: Optional[ReadingStatus] = None
    reading_progress: Optional[int] = None
    custom_tags: Optional[List[str]] = None
    notes: Optional[str] = None


class ChatRequest(BaseModel):
    """问答请求"""
    question: str
    document_ids: Optional[List[str]] = None  # 可指定在某些文档中搜索


class ChatResponse(BaseModel):
    """问答响应"""
    answer: str
    sources: List["SourceInfo"]


class SourceInfo(BaseModel):
    """来源信息"""
    document_id: str
    document_title: str
    page: Optional[int] = None
    content: str
    score: float


# ============ 文档模型 ============

class Document(BaseModel):
    """文档模型"""
    id: str
    filename: str
    title: str
    file_path: str
    file_size: int
    file_type: str  # pdf, docx, epub
    
    # AI分类
    category: str = "其他"
    ai_tags: List[str] = Field(default_factory=list)
    ai_summary: str = ""
    
    # 用户管理
    reading_status: ReadingStatus = ReadingStatus.UNREAD
    reading_progress: int = 0  # 百分比 0-100
    custom_tags: List[str] = Field(default_factory=list)
    notes: str = ""
    
    # 索引状态
    index_status: IndexStatus = IndexStatus.PENDING
    chunk_count: int = 0
    
    # 时间戳
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    class Config:
        use_enum_values = True


class DocumentChunk(BaseModel):
    """文档分块"""
    id: str
    document_id: str
    content: str
    page: Optional[int] = None
    chunk_index: int
    
    class Config:
        use_enum_values = True


# ============ 统计模型 ============

class LibraryStats(BaseModel):
    """知识库统计"""
    total_documents: int
    by_status: dict  # {"unread": 10, "reading": 5, ...}
    by_category: dict  # {"技术/编程": 8, ...}
    total_chunks: int


# 更新前向引用
ChatResponse.model_rebuild()

