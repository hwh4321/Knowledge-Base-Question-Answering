from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import EMBEDDING_MODEL, VECTOR_DB_DIR, RETRIEVAL_K


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(chunks, embeddings):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_DB_DIR),
    )
    print(f"向量库已创建并保存到 {VECTOR_DB_DIR}")
    return vector_store


def load_vector_store(embeddings):
    if VECTOR_DB_DIR.exists() and any(VECTOR_DB_DIR.iterdir()):
        vector_store = Chroma(
            persist_directory=str(VECTOR_DB_DIR),
            embedding_function=embeddings,
        )
        print(f"从 {VECTOR_DB_DIR} 加载了已有向量库")
        return vector_store
    return None


def get_retriever(vector_store):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVAL_K},
    )
