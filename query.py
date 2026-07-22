import os
from typing import TypedDict
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_postgres.vectorstores import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

CONNECTION_STRING = "postgresql+psycopg://myuser:mypassword@localhost:5433/vectordb"
COLLECTION_NAME = "rag_documents_hf"

class RAGState(TypedDict):
    question: str
    context: str
    answer: str

# 1. Configurar embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# 2. Configurar el LLM usando Groq (Llama 3)
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

def retrieve(state: RAGState) -> dict:
    print("--- NODO: RECUPERANDO CONTEXTO ---")
    docs = retriever.invoke(state["question"])
    context = "\n".join([doc.page_content for doc in docs])
    return {"context": context}

def generate(state: RAGState) -> dict:
    print("--- NODO: GENERANDO RESPUESTA ---")
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "Eres un asistente útil y experto. Responde a la pregunta basándote ÚNICAMENTE en el siguiente contexto:\n\n{context}"),
        ("human", "{question}")
    ])
    chain = prompt_template | llm
    response = chain.invoke({"question": state["question"], "context": state["context"]})
    return {"answer": response.content}

workflow = StateGraph(RAGState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

if __name__ == "__main__":
    #pregunta = "¿Cuál es la capital de Colombia?"
    pregunta = "¿Cuál es la moneda de Colombia y cuál es su población aproximada?"
    print(f"Pregunta del usuario: {pregunta}\n")
    
    result = app.invoke({"question": pregunta})
    
    print(f"\nRespuesta Final:\n{result['answer']}")