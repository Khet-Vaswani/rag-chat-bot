import google.generativeai as genai
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from backend.vectorstore import create_vectorstore
import os

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def load_and_index_document(file_path: str):
    # Load PDF
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)

    # Create vectorstore
    vectorstore = create_vectorstore(chunks)

    return vectorstore

def get_answer(query: str, vectorstore):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the following context:
    {context}

    Question: {question}

    Give a clear and detailed answer.
    """)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(query)
    source_docs = retriever.get_relevant_documents(query)

    return answer, source_docs


def load_and_index_document(file_path: str):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    # ✅ Debug — dekho kitne pages load hue
    print(f"Pages loaded: {len(documents)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    
    # ✅ Debug — dekho kitne chunks bane
    print(f"Chunks created: {len(chunks)}")
    print(f"First chunk: {chunks[0].page_content[:100] if chunks else 'NO CHUNKS'}")

    vectorstore = create_vectorstore(chunks)
    return vectorstore