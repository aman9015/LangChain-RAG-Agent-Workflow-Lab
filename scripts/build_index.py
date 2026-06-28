"""Rebuild the persistent local Chroma index from data/knowledge_base."""
from src.ingestion import rebuild_vectorstore

if __name__ == "__main__":
    _, chunks = rebuild_vectorstore()
    print(f"Built Chroma index with {chunks} chunks.")
