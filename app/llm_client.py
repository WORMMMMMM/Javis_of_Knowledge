"""
GLM API 客户端
"""
import httpx
from typing import Optional, List, Dict, Any, AsyncGenerator
from config import GLM_API_KEY, GLM_BASE_URL, GLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS


class GLMClient:
    """智谱GLM API客户端"""
    
    def __init__(
        self,
        api_key: str = GLM_API_KEY,
        base_url: str = GLM_BASE_URL,
        model: str = GLM_MODEL
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.model = model
        
        if not self.api_key:
            raise ValueError("GLM_API_KEY 未配置，请在 .env 文件中设置")
    
    def _get_headers(self) -> dict:
        """获取请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
        stream: bool = False
    ) -> str:
        """发送聊天请求"""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                headers=self._get_headers(),
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            return result["choices"][0]["message"]["content"]
    
    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS
    ) -> AsyncGenerator[str, None]:
        """流式聊天请求"""
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True
        }
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                url,
                headers=self._get_headers(),
                json=payload
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        
                        import json
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            continue
    
    async def generate_summary(self, text: str, max_length: int = 200) -> str:
        """生成文本摘要"""
        messages = [
            {
                "role": "system",
                "content": "你是一个专业的文档摘要助手。请用简洁的语言总结文档的核心内容。"
            },
            {
                "role": "user",
                "content": f"请为以下文档内容生成一个不超过{max_length}字的摘要：\n\n{text}"
            }
        ]
        
        return await self.chat(messages, temperature=0.3)
    
    async def extract_keywords(self, text: str, top_k: int = 5) -> List[str]:
        """提取关键词"""
        messages = [
            {
                "role": "system",
                "content": "你是一个关键词提取助手。请提取文本中最重要的关键词。"
            },
            {
                "role": "user",
                "content": f"请从以下文本中提取{top_k}个最重要的关键词，用逗号分隔：\n\n{text}"
            }
        ]
        
        result = await self.chat(messages, temperature=0.1)
        keywords = [k.strip() for k in result.split(",")]
        return keywords[:top_k]


# 全局客户端实例
_client: Optional[GLMClient] = None


def get_llm_client() -> GLMClient:
    """获取GLM客户端单例"""
    global _client
    if _client is None:
        _client = GLMClient()
    return _client

