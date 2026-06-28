from src.ingestion import get_or_create_vectorstore
from src.llm import get_chat_model
from src.workflow import build_support_workflow

if __name__ == "__main__":
    store = get_or_create_vectorstore()
    workflow = build_support_workflow(store, get_chat_model())
    result = workflow.invoke({"question": "I paid $49.99 12 days ago. What is the refund window?"})
    print(result["answer"])
    print("\nTrace:")
    print("\n".join(result["trace"]))
