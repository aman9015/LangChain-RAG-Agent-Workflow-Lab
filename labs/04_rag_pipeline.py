from src.ingestion import get_or_create_vectorstore

if __name__ == "__main__":
    store = get_or_create_vectorstore()
    results = store.similarity_search("What is the refund policy?", k=3)
    for index, doc in enumerate(results, start=1):
        print(f"\n--- Result {index}: {doc.metadata.get('source')} ---")
        print(doc.page_content[:500])
