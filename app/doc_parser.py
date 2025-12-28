"""
文档解析模块
支持 PDF、DOCX、EPUB 格式
"""
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from ebooklib import epub
from bs4 import BeautifulSoup
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ParsedPage:
    """解析后的页面"""
    page_num: int  # 从1开始
    content: str


@dataclass
class ParsedDocument:
    """解析后的文档"""
    title: str
    pages: List[ParsedPage]
    total_pages: int
    
    @property
    def full_text(self) -> str:
        """获取完整文本"""
        return "\n\n".join(p.content for p in self.pages)
    
    def get_summary_text(self, max_chars: int = 2000) -> str:
        """获取用于摘要的文本（前N个字符）"""
        text = self.full_text
        return text[:max_chars] if len(text) > max_chars else text


class DocumentParser:
    """文档解析器"""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.epub'}
    
    @classmethod
    def parse(cls, file_path: str) -> ParsedDocument:
        """解析文档，自动识别格式"""
        path = Path(file_path)
        ext = path.suffix.lower()
        
        if ext == '.pdf':
            return cls._parse_pdf(path)
        elif ext == '.docx':
            return cls._parse_docx(path)
        elif ext == '.epub':
            return cls._parse_epub(path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
    
    @classmethod
    def _parse_pdf(cls, path: Path) -> ParsedDocument:
        """解析PDF文档"""
        doc = fitz.open(str(path))
        pages = []
        
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text")
            if text.strip():
                pages.append(ParsedPage(page_num=page_num, content=text.strip()))
        
        # 尝试获取标题
        title = doc.metadata.get("title", "") if doc.metadata else ""
        if not title:
            title = path.stem  # 使用文件名作为标题
        
        doc.close()
        
        return ParsedDocument(
            title=title,
            pages=pages,
            total_pages=len(pages)
        )
    
    @classmethod
    def _parse_docx(cls, path: Path) -> ParsedDocument:
        """解析DOCX文档"""
        doc = DocxDocument(str(path))
        
        # DOCX没有真正的"页"概念，我们按段落组合
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        # 将段落按一定数量分组模拟"页"
        PARAGRAPHS_PER_PAGE = 10
        pages = []
        
        for i in range(0, len(paragraphs), PARAGRAPHS_PER_PAGE):
            chunk = paragraphs[i:i + PARAGRAPHS_PER_PAGE]
            page_num = (i // PARAGRAPHS_PER_PAGE) + 1
            pages.append(ParsedPage(
                page_num=page_num,
                content="\n\n".join(chunk)
            ))
        
        # 尝试从核心属性获取标题
        title = doc.core_properties.title if doc.core_properties.title else path.stem
        
        return ParsedDocument(
            title=title,
            pages=pages,
            total_pages=len(pages)
        )
    
    @classmethod
    def _parse_epub(cls, path: Path) -> ParsedDocument:
        """解析EPUB电子书"""
        book = epub.read_epub(str(path))
        
        # 获取标题
        title = book.get_metadata('DC', 'title')
        title = title[0][0] if title else path.stem
        
        pages = []
        page_num = 0
        
        for item in book.get_items():
            if item.get_type() == 9:  # ITEM_DOCUMENT
                page_num += 1
                soup = BeautifulSoup(item.get_content(), 'lxml')
                text = soup.get_text(separator='\n', strip=True)
                
                if text.strip():
                    pages.append(ParsedPage(
                        page_num=page_num,
                        content=text.strip()
                    ))
        
        return ParsedDocument(
            title=title,
            pages=pages,
            total_pages=len(pages)
        )
    
    @classmethod
    def is_supported(cls, filename: str) -> bool:
        """检查文件是否支持"""
        ext = Path(filename).suffix.lower()
        return ext in cls.SUPPORTED_EXTENSIONS
    
    @classmethod
    def get_file_type(cls, filename: str) -> str:
        """获取文件类型"""
        ext = Path(filename).suffix.lower()
        return ext[1:] if ext else "unknown"

