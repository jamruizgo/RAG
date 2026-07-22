import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres.vectorstores import PGVector

load_dotenv()

CONNECTION_STRING = "postgresql+psycopg://myuser:mypassword@localhost:5433/vectordb"
COLLECTION_NAME = "rag_documents_hf" 

def ingest_document(file_path: str):
    print("1. Cargando el documento...")
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    print("2. Dividiendo el texto en fragmentos...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)

    print("3. Creando embeddings (Hugging Face) y almacenando en PGVector...")
    # Se usa un modelo ligero y gratuito que se puede ejecutar de forma local
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    PGVector.from_documents(
        embedding=embeddings,
        documents=splits,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION_STRING,
    )
    print(f" ¡Éxito! Se han ingerido {len(splits)} fragmentos en PGVector.")

if __name__ == "__main__":
    sample_file = "sample.txt"
    
    ingest_document(sample_file)