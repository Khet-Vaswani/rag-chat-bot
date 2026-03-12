import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

class GeminiEmbeddings:
    def __init__(self):
        self.model = "models/gemini-embedding-001"

    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="retrieval_document"
            )
            embeddings.append(result['embedding'])
        return embeddings

    def embed_query(self, text):
        result = genai.embed_content(
            model=self.model,
            content=text,
            task_type="retrieval_query"
        )
        return result['embedding']

    # ✅ Yeh method add karo — ChromaDB require karta hai
    def __call__(self, texts):
        return self.embed_documents(texts)


def get_embeddings():
    return GeminiEmbeddings()