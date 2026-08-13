# query.py
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import *

# ✅ 确保环境变量在加载模型前生效
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


class RAGQuery:
    def __init__(self):
        print("🔧 初始化RAG系统...")
        # ✅ 修复：移除 endpoint 参数
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vectorstore = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=self.embeddings
        )
        print("✅ RAG系统加载完成")

    def search(self, query, k=5):
        """检索相关文档"""
        docs = self.vectorstore.similarity_search(query, k=k)
        return docs

    def generate_answer(self, query, docs):
        """生成回答（带LLM）"""
        context = "\n\n".join([doc.page_content for doc in docs])

        # 尝试使用 Ollama
        if USE_OLLAMA:
            try:
                import ollama
                prompt = f"""请基于以下文档内容回答用户的问题。

文档内容：
{context}

用户问题：{query}

请用中文回答，如果文档中没有相关信息，请明确说明。"""

                response = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response["message"]["content"]
            except Exception as e:
                print(f"⚠️ Ollama连接失败: {e}")
                return self._fallback_answer(query, docs)

        # 尝试使用 OpenAI
        elif OPENAI_API_KEY:
            try:
                import openai
                openai.api_key = OPENAI_API_KEY
                prompt = f"""请基于以下文档内容回答用户的问题。

文档内容：
{context}

用户问题：{query}

请用中文回答，如果文档中没有相关信息，请明确说明。"""

                response = openai.ChatCompletion.create(
                    model=OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"⚠️ OpenAI连接失败: {e}")
                return self._fallback_answer(query, docs)

        else:
            return self._fallback_answer(query, docs)

    def _fallback_answer(self, query, docs):
        """备用方案：只返回检索结果"""
        if not docs:
            return "📚 未找到相关文档，请确保 data 文件夹中有文档并已运行 ingest.py 入库。"

        result = f"📚 找到 {len(docs)} 个相关文档：\n\n"
        for i, doc in enumerate(docs):
            result += f"--- 文档 {i + 1} ---\n"
            result += doc.page_content[:300] + "...\n\n"
        result += "\n💡 提示：请配置 Ollama 或 OpenAI 来获得智能回答"
        return result

    def ask(self, query):
        """完整问答流程"""
        docs = self.search(query)
        answer = self.generate_answer(query, docs)
        return answer, docs


if __name__ == "__main__":
    rag = RAGQuery()
    result, docs = rag.ask("什么是RAG？")
    print(f"\n🤖 回答:\n{result}")