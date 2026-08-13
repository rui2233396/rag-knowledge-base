# ingest.py
import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import *

# ✅ 确保环境变量在加载模型前生效
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


def load_documents(data_dir="./data"):
    """加载data目录下所有文档"""
    documents = []
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"📁 已创建 {data_dir} 目录，请放入文档后重新运行")
        return []

    files = os.listdir(data_dir)
    if not files:
        print(f"⚠️ {data_dir} 目录为空，请放入TXT或PDF文档")
        return []

    for file in files:
        filepath = os.path.join(data_dir, file)
        if file.endswith(".txt"):
            loader = TextLoader(filepath, encoding="utf-8")
            documents.extend(loader.load())
            print(f"✅ 加载TXT: {file}")
        elif file.endswith(".pdf"):
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())
            print(f"✅ 加载PDF: {file}")
        else:
            print(f"⚠️ 跳过不支持的文件: {file}")

    return documents


def split_documents(documents):
    """文档分块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    return splitter.split_documents(documents)


def ingest():
    """入库主流程"""
    print("=" * 50)
    print("📖 开始文档入库")
    print("=" * 50)

    docs = load_documents()
    if not docs:
        print("❌ 没有加载到任何文档，请检查data目录")
        return

    print(f"\n✅ 加载了 {len(docs)} 个文档")

    print("\n✂️ 正在分块...")
    chunks = split_documents(docs)
    print(f"✅ 分成了 {len(chunks)} 个块")

    print("\n🔢 正在生成向量并入库...")
    print(f"⏳ 使用模型: {EMBEDDING_MODEL}")
    print("⏳ 首次运行需要下载模型，大约需要3-5分钟...")
    print("⏳ 下载源: https://hf-mirror.com (国内镜像)")

    # ✅ 修复：移除 endpoint 参数，让系统自动读取 HF_ENDPOINT 环境变量
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR
    )
    vectorstore.persist()

    print(f"\n✅ 入库完成！")
    print(f"📁 向量数据库存储在: {CHROMA_PERSIST_DIR}")
    print(f"📊 共 {len(chunks)} 个文档块")


if __name__ == "__main__":
    ingest()