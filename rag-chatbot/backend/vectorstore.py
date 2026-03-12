from langchain_community.vectorstores import Chroma
from backend.embeddings import get_embeddings

def create_vectorstore(chunks):
    embeddings = get_embeddings()
    
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        persist_directory="./chroma_db"
    )
    return vectorstore

def load_vectorstore():
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    return vectorstore