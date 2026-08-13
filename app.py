# app.py
import streamlit as st
import os
from query import RAGQuery

st.set_page_config(page_title="智能知识库问答", page_icon="🧠")
st.title("🧠 智能知识库问答系统")

st.markdown("""
📖 上传你的文档（TXT/PDF），系统会自动索引并支持智能问答。
""")


@st.cache_resource
def load_rag():
    return RAGQuery()


try:
    rag = load_rag()
    st.success("✅ 系统已就绪")
except Exception as e:
    st.error(f"❌ 系统初始化失败: {e}")
    st.info("请先运行 ingest.py 入库文档")

with st.expander("📤 上传文档", expanded=False):
    uploaded_file = st.file_uploader("选择文件", type=["txt", "pdf"])
    if uploaded_file is not None:
        os.makedirs("./data", exist_ok=True)
        with open(f"./data/{uploaded_file.name}", "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"✅ 已上传: {uploaded_file.name}")

        if st.button("🔄 重新入库"):
            with st.spinner("正在处理文档..."):
                from ingest import ingest

                ingest()
            st.success("✅ 文档已入库！")
            st.rerun()

st.divider()
query = st.text_input("💬 输入你的问题", placeholder="例如：什么是RAG？")

if query:
    with st.spinner("🔍 正在检索并生成回答..."):
        try:
            answer, docs = rag.ask(query)

            col1, col2 = st.columns([2, 1])

            with col1:
                st.subheader("🤖 回答")
                st.write(answer)

            with col2:
                st.subheader("📚 参考文档")
                for i, doc in enumerate(docs):
                    with st.expander(f"文档 {i + 1}"):
                        st.write(doc.page_content[:200] + "...")
        except Exception as e:
            st.error(f"❌ 出错了: {e}")