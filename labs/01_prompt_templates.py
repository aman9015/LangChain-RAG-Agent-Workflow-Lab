from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    "You are a helpful tutor. Explain {topic} in one paragraph for a beginner."
)

if __name__ == "__main__":
    print(prompt.invoke({"topic": "embeddings"}).to_string())
