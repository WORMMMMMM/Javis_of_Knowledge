"""
FastAPI 路由模块
提供 RESTful API 接口
"""
import uuid
import shutil
import asyncio
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config import UPLOAD_DIR, DATA_DIR
from app.models import (
    Document, DocumentUpdateRequest, ChatRequest, ChatResponse,
    ReadingStatus, IndexStatus, LibraryStats, SourceInfo
)
from app.doc_parser import DocumentParser
from app.chunker import TextChunker
from app.indexer import get_indexer, IndexedChunk
from app.classifier import get_classifier
from app.library import get_library_manager, LibraryManager
from app.answerer import get_answerer


# 创建FastAPI应用
app = FastAPI(
    title="JarvisOfYourKnowledge",
    description="AI个人知识库 - 文档管理、智能分类、RAG问答",
    version="1.0.0"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ============ 健康检查 ============

@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "message": "JarvisOfYourKnowledge is running"}


# ============ 文档管理 ============

@app.post("/api/documents/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    上传文档
    支持 PDF、DOCX、EPUB 格式
    """
    # 检查文件格式
    if not DocumentParser.is_supported(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式。支持的格式：PDF, DOCX, EPUB"
        )
    
    # 生成文档ID
    doc_id = str(uuid.uuid4())[:8]
    
    # 保存文件
    file_ext = Path(file.filename).suffix.lower()
    save_path = UPLOAD_DIR / f"{doc_id}{file_ext}"
    
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # 获取文件大小
    file_size = save_path.stat().st_size
    
    # 创建文档记录
    library = await get_library_manager()
    doc = Document(
        id=doc_id,
        filename=file.filename,
        title=Path(file.filename).stem,  # 先用文件名作为标题
        file_path=str(save_path),
        file_size=file_size,
        file_type=DocumentParser.get_file_type(file.filename),
        index_status=IndexStatus.PENDING,
        created_at=datetime.now(),
        updated_at=datetime.now()
    )
    
    await library.add_document(doc)
    
    # 后台处理：解析、分类、索引
    background_tasks.add_task(process_document, doc_id)
    
    return {
        "id": doc_id,
        "filename": file.filename,
        "message": "文档上传成功，正在后台处理..."
    }


async def process_document(doc_id: str):
    """后台处理文档：解析、分类、索引"""
    library = await get_library_manager()
    
    try:
        # 更新状态为处理中
        await library.update_document(doc_id, index_status=IndexStatus.INDEXING)
        
        # 获取文档信息
        doc = await library.get_document(doc_id)
        if not doc:
            return
        
        # 1. 解析文档
        parsed = DocumentParser.parse(doc.file_path)
        
        # 更新标题
        if parsed.title and parsed.title != doc.filename:
            await library.update_document(doc_id, title=parsed.title)
        
        # 2. AI分类
        classifier = get_classifier()
        summary_text = parsed.get_summary_text(2000)
        
        try:
            classification = await classifier.classify(parsed.title, summary_text)
            await library.update_document(
                doc_id,
                category=classification.category,
                ai_tags=classification.tags,
                ai_summary=classification.summary
            )
        except Exception as e:
            print(f"分类失败: {e}")
        
        # 3. 分块
        chunker = TextChunker()
        pages_data = [
            {"page_num": p.page_num, "content": p.content}
            for p in parsed.pages
        ]
        text_chunks = chunker.chunk_pages(pages_data)
        
        # 4. 索引
        indexer = get_indexer()
        indexed_chunks = [
            IndexedChunk(
                chunk_id=f"{doc_id}_{c.chunk_index}",
                document_id=doc_id,
                content=c.content,
                page=c.page,
                chunk_index=c.chunk_index
            )
            for c in text_chunks
        ]
        
        indexer.add_chunks(indexed_chunks)
        
        # 5. 更新状态为就绪
        await library.update_document(
            doc_id,
            index_status=IndexStatus.READY,
            chunk_count=len(indexed_chunks)
        )
        
        print(f"文档处理完成: {doc_id}, {len(indexed_chunks)} 个分块")
        
    except Exception as e:
        print(f"文档处理失败: {doc_id}, 错误: {e}")
        await library.update_document(doc_id, index_status=IndexStatus.FAILED)


@app.get("/api/documents")
async def list_documents(
    status: Optional[str] = Query(None, description="阅读状态过滤"),
    category: Optional[str] = Query(None, description="分类过滤"),
    search: Optional[str] = Query(None, description="标题搜索"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0)
):
    """获取文档列表"""
    library = await get_library_manager()
    
    reading_status = None
    if status:
        try:
            reading_status = ReadingStatus(status)
        except ValueError:
            pass
    
    documents = await library.get_all_documents(
        reading_status=reading_status,
        category=category,
        search_title=search,
        limit=limit,
        offset=offset
    )
    
    return {"documents": [doc.model_dump() for doc in documents]}


@app.get("/api/documents/{doc_id}")
async def get_document(doc_id: str):
    """获取单个文档详情"""
    library = await get_library_manager()
    doc = await library.get_document(doc_id)
    
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    return doc.model_dump()


@app.patch("/api/documents/{doc_id}")
async def update_document(doc_id: str, request: DocumentUpdateRequest):
    """更新文档信息"""
    library = await get_library_manager()
    
    doc = await library.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    updates = request.model_dump(exclude_none=True)
    updated_doc = await library.update_document(doc_id, **updates)
    
    return updated_doc.model_dump()


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档"""
    library = await get_library_manager()
    
    # 先删除索引
    indexer = get_indexer()
    indexer.remove_document(doc_id)
    
    # 再删除文档记录和文件
    success = await library.delete_document(doc_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    return {"message": "文档已删除"}


# ============ 统计信息 ============

@app.get("/api/stats")
async def get_stats():
    """获取知识库统计信息"""
    library = await get_library_manager()
    stats = await library.get_stats()
    return stats.model_dump()


@app.get("/api/categories")
async def get_categories():
    """获取所有分类"""
    library = await get_library_manager()
    categories = await library.get_all_categories()
    return {"categories": categories}


@app.get("/api/tags")
async def get_tags():
    """获取所有标签"""
    library = await get_library_manager()
    tags = await library.get_all_tags()
    return {"tags": tags}


# ============ 问答 ============

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """RAG问答"""
    answerer = get_answerer()
    
    result = await answerer.answer(
        question=request.question,
        document_ids=request.document_ids
    )
    
    return ChatResponse(
        answer=result.answer,
        sources=result.sources
    )


# ============ 前端页面 ============

@app.get("/")
async def index():
    """返回前端页面"""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Welcome to JarvisOfYourKnowledge API", "docs": "/docs"}

