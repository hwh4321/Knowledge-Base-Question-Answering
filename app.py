"""本地知识库问答系统 - Streamlit Web 界面

使用方式:
    streamlit run app.py
"""

import streamlit as st
from document_loader import load_documents, split_documents
from vector_store import get_embeddings, create_vector_store
from qa_chain import init_rag_chain

st.set_page_config(page_title="知识库问答系统", page_icon="📚", layout="wide")

st.title("📚 本地知识库问答系统")
st.caption("基于 LangChain + ChromaDB + RAG 的智能问答系统")

# 侧边栏
with st.sidebar:
    st.header("⚙️ 系统配置")

    if st.button("🔄 重新构建知识库", use_container_width=True):
        with st.spinner("正在构建向量库..."):
            documents = load_documents()
            chunks = split_documents(documents)
            create_vector_store(chunks, get_embeddings())
            st.session_state.chain = None
        st.success("知识库构建完成!")

    st.divider()
    st.markdown("### 知识库内容")
    st.markdown("- Python 高级特性")
    st.markdown("- 机器学习核心概念")
    st.markdown("- 深度学习基础知识")
    st.markdown("- LangChain 框架介绍")

    st.divider()
    st.caption("Tech Stack: LangChain | ChromaDB | HuggingFace | OpenAI API")

# 初始化会话状态
if "chain" not in st.session_state:
    st.session_state.chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# 加载系统
if st.session_state.chain is None:
    with st.spinner("正在初始化系统..."):
        st.session_state.chain = init_rag_chain()
    st.success("系统就绪! 你可以开始提问了。")

# 聊天历史
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 问答
if question := st.chat_input("输入你的问题..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            answer = st.session_state.chain.invoke({"input": question})
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
