from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KNOWLEDGE_DIR,
    SUPPORTED_SUFFIXES,
    VECTORSTORE_DIR,
    ensure_directories,
)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Use local Hugging Face embeddings so retrieval has no embedding API cost."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_document(path: Path) -> list[Document]:
    """Load TXT, Markdown, or PDF into LangChain Documents."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        from langchain_community.document_loaders import TextLoader

        docs = TextLoader(str(path), encoding="utf-8").load()
    elif suffix == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        docs = PyPDFLoader(str(path)).load()
    else:
        raise ValueError(f"Unsupported file type: {path.name}")

    for doc in docs:
        doc.metadata["source"] = path.name
        doc.metadata["source_path"] = str(path)
    return docs


def load_documents(directory: Path = KNOWLEDGE_DIR) -> list[Document]:
    """Read every supported document in a directory, in a predictable order."""
    if not directory.exists():
        return []

    documents: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            documents.extend(load_document(path))
    return documents


def split_documents(documents: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(documents))


def vectorstore_exists() -> bool:
    return (VECTORSTORE_DIR / "chroma.sqlite3").exists()


def load_vectorstore() -> Chroma:
    ensure_directories()
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=get_embeddings(),
    )


def rebuild_vectorstore(directory: Path = KNOWLEDGE_DIR) -> tuple[Chroma, int]:
    """Delete the old local index and rebuild it from the selected knowledge folder."""
    ensure_directories()
    documents = load_documents(directory)
    if not documents:
        raise ValueError(f"No supported documents found in {directory}")

    chunks = split_documents(documents)
    if VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTORSTORE_DIR),
    )
    return store, len(chunks)


def get_or_create_vectorstore() -> Chroma:
    """Return the persisted Chroma index, creating it from starter documents once."""
    if vectorstore_exists():
        return load_vectorstore()
    store, _ = rebuild_vectorstore()
    return store
