from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

prompt = ChatPromptTemplate.from_template("Give a short project idea involving {topic}.")
# LCEL: the output of prompt is passed into this RunnableLambda.
chain = prompt | RunnableLambda(lambda messages: messages.to_string())

if __name__ == "__main__":
    print(chain.invoke({"topic": "RAG"}))
