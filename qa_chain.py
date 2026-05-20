from operator import itemgetter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from document_loader import load_documents, split_documents
from vector_store import get_embeddings, create_vector_store, load_vector_store, get_retriever

SYSTEM_PROMPT = """你是一个专业的知识库问答助手。请根据以下检索到的上下文信息回答用户的问题。
如果上下文中没有相关信息，请如实告知用户，不要编造内容。

上下文信息:
{context}"""


def get_llm():
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        temperature=0.3,
    )


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_qa_chain(retriever, llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])

    rag_chain = (
        {
            "context": itemgetter("input") | retriever | format_docs,
            "input": itemgetter("input"),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


def init_rag_chain(rebuild=False):
    embeddings = get_embeddings()
    vector_store = load_vector_store(embeddings)
    if vector_store is None or rebuild:
        documents = load_documents()
        chunks = split_documents(documents)
        vector_store = create_vector_store(chunks, embeddings)
    retriever = get_retriever(vector_store)
    llm = get_llm()
    return create_qa_chain(retriever, llm)
