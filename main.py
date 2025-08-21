from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from logic import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an exeprt in answering questions about a restaurant

Here are some reviews from customers: {reviews}

Here is the question to answer: {question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n**********************************************************")
    question = input("Ask your question or 'quit':   ")
    if question == "quit":
        break
    print("----------\n\n")
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)