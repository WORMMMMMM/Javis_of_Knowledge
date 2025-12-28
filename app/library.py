"""
知识库管理模块
处理文档的CRUD操作、阅读状态管理、标签管理等
"""
import uuid
import aiosqlite
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

from config import DB_PATH, UPLOAD_DIR
from app.models import Document, ReadingStatus, IndexStatus, LibraryStats


class LibraryManager:
    """知识库管理器"""
    
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._initialized = False
    
    async def initialize(self):
        """初始化数据库"""
        if self._initialized:
            return
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    file_type TEXT NOT NULL,
                    
                    category TEXT DEFAULT '其他',
                    ai_tags TEXT DEFAULT '[]',
                    ai_summary TEXT DEFAULT '',
                    
                    reading_status TEXT DEFAULT 'unread',
                    reading_progress INTEGER DEFAULT 0,
                    custom_tags TEXT DEFAULT '[]',
                    notes TEXT DEFAULT '',
                    
                    index_status TEXT DEFAULT 'pending',
                    chunk_count INTEGER DEFAULT 0,
                    
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            
            # 创建索引
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_reading_status 
                ON documents(reading_status)
            """)
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_category 
                ON documents(category)
            """)
            
            await db.commit()
        
        self._initialized = True
    
    async def add_document(self, doc: Document) -> Document:
        """添加文档"""
        await self.initialize()
        
        import json
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT INTO documents (
                    id, filename, title, file_path, file_size, file_type,
                    category, ai_tags, ai_summary,
                    reading_status, reading_progress, custom_tags, notes,
                    index_status, chunk_count,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc.id, doc.filename, doc.title, doc.file_path, doc.file_size, doc.file_type,
                doc.category, json.dumps(doc.ai_tags), doc.ai_summary,
                doc.reading_status, doc.reading_progress, json.dumps(doc.custom_tags), doc.notes,
                doc.index_status, doc.chunk_count,
                doc.created_at.isoformat(), doc.updated_at.isoformat()
            ))
            await db.commit()
        
        return doc
    
    async def get_document(self, doc_id: str) -> Optional[Document]:
        """获取单个文档"""
        await self.initialize()
        
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM documents WHERE id = ?",
                (doc_id,)
            )
            row = await cursor.fetchone()
            
            if row:
                return self._row_to_document(row)
            return None
    
    async def get_all_documents(
        self,
        reading_status: Optional[ReadingStatus] = None,
        category: Optional[str] = None,
        search_title: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Document]:
        """获取文档列表"""
        await self.initialize()
        
        query = "SELECT * FROM documents WHERE 1=1"
        params = []
        
        if reading_status:
            query += " AND reading_status = ?"
            params.append(reading_status.value if isinstance(reading_status, ReadingStatus) else reading_status)
        
        if category:
            query += " AND category = ?"
            params.append(category)
        
        if search_title:
            query += " AND title LIKE ?"
            params.append(f"%{search_title}%")
        
        query += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(query, params)
            rows = await cursor.fetchall()
            
            return [self._row_to_document(row) for row in rows]
    
    async def update_document(
        self,
        doc_id: str,
        **updates
    ) -> Optional[Document]:
        """更新文档"""
        await self.initialize()
        
        import json
        
        # 允许更新的字段
        allowed_fields = {
            'title', 'category', 'ai_tags', 'ai_summary',
            'reading_status', 'reading_progress', 'custom_tags', 'notes',
            'index_status', 'chunk_count'
        }
        
        # 过滤有效字段
        valid_updates = {k: v for k, v in updates.items() if k in allowed_fields and v is not None}
        
        if not valid_updates:
            return await self.get_document(doc_id)
        
        # JSON字段处理
        if 'ai_tags' in valid_updates:
            valid_updates['ai_tags'] = json.dumps(valid_updates['ai_tags'])
        if 'custom_tags' in valid_updates:
            valid_updates['custom_tags'] = json.dumps(valid_updates['custom_tags'])
        if 'reading_status' in valid_updates and isinstance(valid_updates['reading_status'], ReadingStatus):
            valid_updates['reading_status'] = valid_updates['reading_status'].value
        if 'index_status' in valid_updates and isinstance(valid_updates['index_status'], IndexStatus):
            valid_updates['index_status'] = valid_updates['index_status'].value
        
        # 更新时间
        valid_updates['updated_at'] = datetime.now().isoformat()
        
        # 构建SQL
        set_clause = ", ".join(f"{k} = ?" for k in valid_updates.keys())
        values = list(valid_updates.values()) + [doc_id]
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                f"UPDATE documents SET {set_clause} WHERE id = ?",
                values
            )
            await db.commit()
        
        return await self.get_document(doc_id)
    
    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        await self.initialize()
        
        doc = await self.get_document(doc_id)
        if not doc:
            return False
        
        # 删除文件
        file_path = Path(doc.file_path)
        if file_path.exists():
            file_path.unlink()
        
        # 删除数据库记录
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            await db.commit()
        
        return True
    
    async def get_stats(self) -> LibraryStats:
        """获取知识库统计"""
        await self.initialize()
        
        async with aiosqlite.connect(self.db_path) as db:
            # 总数
            cursor = await db.execute("SELECT COUNT(*) FROM documents")
            total = (await cursor.fetchone())[0]
            
            # 按状态统计
            cursor = await db.execute("""
                SELECT reading_status, COUNT(*) 
                FROM documents 
                GROUP BY reading_status
            """)
            by_status = dict(await cursor.fetchall())
            
            # 按分类统计
            cursor = await db.execute("""
                SELECT category, COUNT(*) 
                FROM documents 
                GROUP BY category
            """)
            by_category = dict(await cursor.fetchall())
            
            # 总chunk数
            cursor = await db.execute("SELECT SUM(chunk_count) FROM documents")
            total_chunks = (await cursor.fetchone())[0] or 0
        
        return LibraryStats(
            total_documents=total,
            by_status=by_status,
            by_category=by_category,
            total_chunks=total_chunks
        )
    
    async def get_all_categories(self) -> List[str]:
        """获取所有分类"""
        await self.initialize()
        
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT DISTINCT category FROM documents ORDER BY category"
            )
            rows = await cursor.fetchall()
            return [row[0] for row in rows]
    
    async def get_all_tags(self) -> List[str]:
        """获取所有标签（AI标签 + 自定义标签）"""
        await self.initialize()
        
        import json
        
        all_tags = set()
        
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("SELECT ai_tags, custom_tags FROM documents")
            rows = await cursor.fetchall()
            
            for row in rows:
                ai_tags = json.loads(row[0]) if row[0] else []
                custom_tags = json.loads(row[1]) if row[1] else []
                all_tags.update(ai_tags)
                all_tags.update(custom_tags)
        
        return sorted(list(all_tags))
    
    def _row_to_document(self, row: aiosqlite.Row) -> Document:
        """将数据库行转换为Document对象"""
        import json
        
        return Document(
            id=row['id'],
            filename=row['filename'],
            title=row['title'],
            file_path=row['file_path'],
            file_size=row['file_size'],
            file_type=row['file_type'],
            category=row['category'],
            ai_tags=json.loads(row['ai_tags']) if row['ai_tags'] else [],
            ai_summary=row['ai_summary'] or '',
            reading_status=row['reading_status'],
            reading_progress=row['reading_progress'],
            custom_tags=json.loads(row['custom_tags']) if row['custom_tags'] else [],
            notes=row['notes'] or '',
            index_status=row['index_status'],
            chunk_count=row['chunk_count'],
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at'])
        )
    
    @staticmethod
    def generate_id() -> str:
        """生成唯一ID"""
        return str(uuid.uuid4())[:8]


# 全局管理器实例
_manager: Optional[LibraryManager] = None


async def get_library_manager() -> LibraryManager:
    """获取知识库管理器单例"""
    global _manager
    if _manager is None:
        _manager = LibraryManager()
        await _manager.initialize()
    return _manager

