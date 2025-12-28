"""
问答生成模块
基于检索结果生成带引用的回答
"""
from typing import List, Optional
from dataclasses import dataclass

from app.llm_client import get_llm_client
from app.retriever import get_retriever, RetrievalResult
from app.library import get_library_manager
from app.models import SourceInfo


@dataclass
class AnswerResult:
    """问答结果"""
    answer: str
    sources: List[SourceInfo]


class RAGAnswerer:
    """RAG问答器"""
    
    def __init__(self):
        self.llm = get_llm_client()
        self.retriever = get_retriever()
    
    async def answer(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5
    ) -> AnswerResult:
        """
        回答问题
        
        Args:
            question: 用户问题
            document_ids: 限定搜索的文档ID列表
            top_k: 检索的证据数量
        
        Returns:
            包含答案和来源的结果
        """
        # 检索相关证据
        retrieval_results = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            document_ids=document_ids
        )
        
        if not retrieval_results:
            return AnswerResult(
                answer="抱歉，未找到相关内容。请尝试换一种问法，或确认已上传相关文档。",
                sources=[]
            )
        
        # 获取文档标题映射
        library = await get_library_manager()
        doc_titles = {}
        for result in retrieval_results:
            doc_id = result.chunk.document_id
            if doc_id not in doc_titles:
                doc = await library.get_document(doc_id)
                doc_titles[doc_id] = doc.title if doc else "未知文档"
        
        # 构建证据文本
        evidence_text = self._build_evidence_text(retrieval_results, doc_titles)
        
        # 生成回答
        answer = await self._generate_answer(question, evidence_text)
        
        # 构建来源信息
        sources = [
            SourceInfo(
                document_id=r.chunk.document_id,
                document_title=doc_titles.get(r.chunk.document_id, "未知文档"),
                page=r.chunk.page,
                content=r.chunk.content[:200] + "..." if len(r.chunk.content) > 200 else r.chunk.content,
                score=r.score
            )
            for r in retrieval_results
        ]
        
        return AnswerResult(answer=answer, sources=sources)
    
    def _build_evidence_text(
        self,
        results: List[RetrievalResult],
        doc_titles: dict
    ) -> str:
        """构建证据文本"""
        evidence_parts = []
        
        for i, result in enumerate(results, 1):
            doc_title = doc_titles.get(result.chunk.document_id, "未知文档")
            page_info = f"第{result.chunk.page}页" if result.chunk.page else ""
            
            evidence_parts.append(f"""
[证据{i}] 来源：《{doc_title}》{page_info}
{result.chunk.content}
""".strip())
        
        return "\n\n".join(evidence_parts)
    
    async def _generate_answer(
        self,
        question: str,
        evidence: str
    ) -> str:
        """使用LLM生成回答"""
        
        system_prompt = """你是一个专业的知识库问答助手。请根据提供的证据回答用户的问题。

回答要求：
1. 只基于证据内容回答，不要编造信息
2. 在回答中用 [来源X] 的格式标注信息出处
3. 如果证据无法回答问题，诚实说明
4. 回答要简洁准确，逻辑清晰
5. 如果有多个相关证据，综合分析后回答"""

        user_prompt = f"""请根据以下证据回答问题。

问题：{question}

证据：
{evidence}

请基于以上证据回答问题，并标注来源："""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        return await self.llm.chat(messages)
    
    async def suggest_related_questions(
        self,
        question: str,
        answer: str
    ) -> List[str]:
        """生成相关问题建议"""
        
        prompt = f"""基于以下问答内容，生成3个用户可能感兴趣的相关问题：

用户问题：{question}
回答：{answer}

请只返回3个问题，每行一个，不要编号："""

        messages = [
            {"role": "user", "content": prompt}
        ]
        
        result = await self.llm.chat(messages, temperature=0.7)
        
        # 解析结果
        questions = [
            q.strip().lstrip("0123456789.、)）- ")
            for q in result.strip().split("\n")
            if q.strip()
        ]
        
        return questions[:3]


# 全局问答器实例
_answerer: Optional[RAGAnswerer] = None


def get_answerer() -> RAGAnswerer:
    """获取问答器单例"""
    global _answerer
    if _answerer is None:
        _answerer = RAGAnswerer()
    return _answerer

