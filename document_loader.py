from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import KNOWLEDGE_DIR, CHUNK_SIZE, CHUNK_OVERLAP


_LOADERS = {
    ".txt": lambda p: TextLoader(str(p), encoding="utf-8"),
    ".md":  lambda p: TextLoader(str(p), encoding="utf-8"),
    ".pdf": lambda p: PyPDFLoader(str(p)),
}


def load_documents():
    documents = []
    for file_path in KNOWLEDGE_DIR.iterdir():
        loader_fn = _LOADERS.get(file_path.suffix)
        if loader_fn:
            documents.extend(loader_fn(file_path).load())
    print(f"加载了 {len(documents)} 个文档")
    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"文档被分割为 {len(chunks)} 个文本块")
    return chunks
