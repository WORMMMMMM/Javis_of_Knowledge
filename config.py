"""
JarvisOfYourKnowledge - 配置文件
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============ 路径配置 ============
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
DB_PATH = DATA_DIR / "library.sqlite"

# 确保目录存在
for dir_path in [DATA_DIR, UPLOAD_DIR, INDEX_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============ GLM API 配置 ============
GLM_API_KEY = os.getenv("GLM_API_KEY", "")
GLM_BASE_URL = os.getenv("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
GLM_MODEL = os.getenv("GLM_MODEL", "glm-4-flash")

# ============ Embedding 模型配置 ============
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# ============ 分块配置 ============
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))  # 分块目标字数
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))  # 块间重叠字数

# ============ 检索配置 ============
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))  # 返回的证据数量
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.5"))  # 向量分数权重
HYBRID_BETA = float(os.getenv("HYBRID_BETA", "0.5"))  # BM25 分数权重

# ============ LLM 配置 ============
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# ============ 服务配置 ============
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# ============ 分类配置 ============
# 预定义的文档分类
DOCUMENT_CATEGORIES = [
    "技术/编程",
    "学术论文",
    "文学/小说",
    "历史/传记",
    "商业/管理",
    "科普/教育",
    "哲学/心理",
    "艺术/设计",
    "其他"
]

