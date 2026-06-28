"""RAG pipeline: load PDF, split, embedding, FAISS retrieval."""
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    return loader.load()


def split_text(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(chunks, embedding_model):
    return FAISS.from_documents(chunks, embedding_model)


def build_vector_store_from_pdf(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    docs = load_pdf(file_path)
    chunks = split_text(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embed_model = get_embedding_model(model_name=embedding_model_name)
    vector_store = create_vector_store(chunks, embed_model)
    return vector_store, chunks


def format_docs(docs) -> str:
    formatted = []
    for doc in docs:
        page = doc.metadata.get("page")
        page_label = f"Halaman {int(page) + 1}" if page is not None else "Halaman -"
        formatted.append(f"[{page_label}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def retrieve_context(vector_store, query: str, top_k: int = 3) -> str:
    docs = vector_store.similarity_search(query, k=top_k)
    return format_docs(docs)
