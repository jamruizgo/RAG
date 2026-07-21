import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.vectorstores import PGVector

# Cargar variables de entorno (como OPENAI_API_KEY)
load_dotenv()

CONNECTION_STRING = "postgresql+psycopg://myuser:mypassword@localhost:5432/vectordb"
COLLECTION_NAME = "rag_documents"

def ingest_document(file_path: str):
    print("1. Cargando el documento...")
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    print("2. Dividiendo el texto en fragmentos...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    print("3. Creando embeddings y almacenando en PGVector...")
    embeddings = OpenAIEmbeddings()
    
    # PGVector.from_documents se encarga de crear la tabla y almacenar los vectores
    PGVector.from_documents(
        embedding=embeddings,
        documents=splits,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION_STRING,
    )
    print(f"✅ ¡Éxito! Se han ingerido {len(splits)} fragmentos en PGVector.")

if __name__ == "__main__":
    # Creamos un archivo de prueba para ingerir si no existe
    sample_file = "sample.txt"
    if not os.path.exists(sample_file):
        with open(sample_file, "w", encoding="utf-8") as f:
            f.write("LangGraph es una biblioteca para construir aplicaciones con estado y multi-agente utilizando LLMs, basada en LangChain. PGVector es una extensión de código abierto para PostgreSQL que permite almacenar vectores y realizar búsquedas de similitud a gran escala.")
    
    ingest_document(sample_file)