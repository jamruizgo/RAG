import os
from typing import TypedDict
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres.vectorstores import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

CONNECTION_STRING = "postgresql+psycopg://myuser:mypassword@localhost:5432/vectordb"
COLLECTION_NAME = "rag_documents"

# 1. Definir el Estado (State) del flujo
class RAGState(TypedDict):
    question: str
    context: str
    answer: str

# 2. Configurar la conexión a PGVector y el LLM
embeddings = OpenAIEmbeddings()
vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
)
# Configurar el retriever para devolver los 2 resultados más relevantes
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# 3. Definir los Nodos (Nodes)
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

# 4. Construir y compilar el Grafo (LangGraph)
workflow = StateGraph(RAGState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

# Definir el flujo: Inicio -> Retrieve -> Generate -> Fin
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

if __name__ == "__main__":
    pregunta = "¿Para qué sirve PGVector?"
    print(f"Pregunta del usuario: {pregunta}\n")
    
    # Ejecutar el grafo
    result = app.invoke({"question": pregunta})
    
    print(f"\nRespuesta Final:\n{result['answer']}")