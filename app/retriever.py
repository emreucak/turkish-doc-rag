# app/retriever.py

from langchain.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def retrieve_docs(query: str, index_path="vector_store", top_k: int = 3) -> list:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    docs = db.similarity_search(query, k=top_k)
    return docs

    # FAISS indexini yükle
    db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True,index_name="index")

    # Benzer dokümanları getir
    docs = db.similarity_search(query, k=top_k)  # top_k ile gelen değeri kullan

    return docs
