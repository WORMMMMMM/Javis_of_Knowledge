"""
AI 文档分类模块
使用 GLM 对文档进行智能分类和标签提取
"""
from typing import List, Optional
from dataclasses import dataclass
import json
import re

from config import DOCUMENT_CATEGORIES
from app.llm_client import get_llm_client


@dataclass
class ClassificationResult:
    """分类结果"""
    category: str
    confidence: float
    tags: List[str]
    summary: str


class DocumentClassifier:
    """文档分类器"""
    
    def __init__(self):
        self.categories = DOCUMENT_CATEGORIES
        self.client = get_llm_client()
    
    async def classify(
        self,
        title: str,
        content_summary: str
    ) -> ClassificationResult:
        """对文档进行分类"""
        
        categories_str = "、".join(self.categories)
        
        prompt = f"""请分析以下文档，完成分类和标签提取任务。

文档标题：{title}

文档内容摘要：
{content_summary}

请按以下JSON格式返回结果（只返回JSON，不要其他内容）：
{{
    "category": "从以下类别中选择最合适的一个：{categories_str}",
    "confidence": 0.0到1.0之间的置信度,
    "tags": ["标签1", "标签2", "标签3"],  // 3-5个描述性标签
    "summary": "一句话概括文档主要内容（不超过100字）"
}}
"""
        
        messages = [
            {
                "role": "system",
                "content": "你是一个专业的文档分类助手。请严格按照要求的JSON格式返回结果。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        try:
            response = await self.client.chat(messages, temperature=0.1)
            result = self._parse_response(response)
            return result
        except Exception as e:
            # 分类失败时返回默认结果
            return ClassificationResult(
                category="其他",
                confidence=0.0,
                tags=[],
                summary=f"分类失败: {str(e)}"
            )
    
    def _parse_response(self, response: str) -> ClassificationResult:
        """解析LLM响应"""
        # 尝试提取JSON
        json_match = re.search(r'\{[\s\S]*\}', response)
        if not json_match:
            raise ValueError("无法解析分类结果")
        
        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            raise ValueError("JSON解析失败")
        
        # 验证分类是否在预定义列表中
        category = data.get("category", "其他")
        if category not in self.categories:
            # 尝试模糊匹配
            category = self._fuzzy_match_category(category)
        
        return ClassificationResult(
            category=category,
            confidence=min(1.0, max(0.0, float(data.get("confidence", 0.5)))),
            tags=data.get("tags", [])[:5],
            summary=data.get("summary", "")[:200]
        )
    
    def _fuzzy_match_category(self, category: str) -> str:
        """模糊匹配分类"""
        category_lower = category.lower()
        
        # 关键词映射
        keyword_map = {
            "技术/编程": ["技术", "编程", "代码", "软件", "开发", "程序", "计算机", "算法"],
            "学术论文": ["论文", "学术", "研究", "实验", "科研", "期刊"],
            "文学/小说": ["文学", "小说", "故事", "散文", "诗歌", "文艺"],
            "历史/传记": ["历史", "传记", "人物", "回忆录", "纪实"],
            "商业/管理": ["商业", "管理", "经济", "金融", "创业", "投资", "营销"],
            "科普/教育": ["科普", "教育", "教程", "入门", "指南", "学习"],
            "哲学/心理": ["哲学", "心理", "思想", "认知", "意识"],
            "艺术/设计": ["艺术", "设计", "美术", "音乐", "摄影", "建筑"]
        }
        
        for cat, keywords in keyword_map.items():
            for kw in keywords:
                if kw in category_lower or kw in category:
                    return cat
        
        return "其他"


# 全局分类器实例
_classifier: Optional[DocumentClassifier] = None


def get_classifier() -> DocumentClassifier:
    """获取分类器单例"""
    global _classifier
    if _classifier is None:
        _classifier = DocumentClassifier()
    return _classifier

