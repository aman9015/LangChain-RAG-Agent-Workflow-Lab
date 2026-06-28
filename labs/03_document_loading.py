from pathlib import Path
from src.ingestion import load_document

sample_file = Path("sample_data/varanasi_overview.txt")

if __name__ == "__main__":
    documents = load_document(sample_file)
    print(f"Loaded {len(documents)} document(s).")
    print(documents[0].page_content[:500])
