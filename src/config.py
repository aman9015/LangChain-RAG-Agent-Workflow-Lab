from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
KNOWLEDGE_DIR = DATA_DIR / "knowledge_base"
SAMPLE_DATA_DIR = ROOT_DIR / "sample_data"
STORAGE_DIR = ROOT_DIR / "storage"
VECTORSTORE_DIR = STORAGE_DIR / "vectorstore"
UPLOAD_DIR = STORAGE_DIR / "uploads"

COLLECTION_NAME = "support_knowledge_base"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def ensure_directories() -> None:
    """Create runtime folders ignored by Git when they do not exist."""
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
