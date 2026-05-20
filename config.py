import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# HuggingFace 镜像 (国内加速)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 知识库文档目录
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

# 向量数据库持久化目录
VECTOR_DB_DIR = BASE_DIR / "chroma_db"

# 本地 Embedding 模型 (支持中文)
EMBEDDING_MODEL = str(Path.home() / ".cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e")

# 文本分块参数
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# 检索参数
RETRIEVAL_K = 4

# LLM API 配置 - 支持 OpenAI / DeepSeek / 其他兼容接口
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
