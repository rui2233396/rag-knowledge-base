# config.py
import os

# ========== 强制使用 HF 镜像源 ==========
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# ========== 向量模型配置 ==========
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

# ========== Ollama 配置 ==========
OLLAMA_MODEL = "qwen2.5:3b"
USE_OLLAMA = True

# ========== OpenAI 配置（备用） ==========
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-3.5-turbo"

# ========== 向量数据库配置 ==========
CHROMA_PERSIST_DIR = "./chroma_db"

# ========== 检索参数 ==========
TOP_K = 5
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50