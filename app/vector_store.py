# Amaçları:
# Embedding modelini yükler (Hugging Face ya da OpenAI değil, lokalde çalışan bir SentenceTransformer gibi olabilir)
# Verilen döküman chunk'larını embed eder
# Embedding’leri FAISS vektör veritabanına kaydeder
# Kaydedilen vektörlerden sorgu yapılmasını sağlar


# app/vector_store.py

import os
import faiss
import pickle
import logging
from typing import List
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)

class VectorStore:
    def __init__(self, db_path="vector_store/index.faiss", model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.db_path = db_path
        self.index = None
        self.documents = []
        self.dimension = self.model.get_sentence_embedding_dimension()

        if os.path.exists(db_path):
            self._load_index()
        else:
            self.index = faiss.IndexFlatL2(self.dimension)
            logging.info("Yeni FAISS index oluşturuldu.")

    def add_documents(self, docs: List[Document]):
        texts = [doc.page_content for doc in docs]
        vectors = self.model.encode(texts)
        self.index.add(vectors)
        self.documents.extend(docs)
        logging.info(f"{len(docs)} doküman embedding olarak eklendi.")
        self._save_index()

    def search(self, query: str, top_k=5) -> List[Document]:
        query_vector = self.model.encode([query])
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for idx in indices[0]:
            if idx < len(self.documents):
                results.append(self.documents[idx])
        return results

    def _save_index(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        faiss.write_index(self.index, self.db_path)
        with open(self.db_path + ".pkl", "wb") as f:
            pickle.dump(self.documents, f)
        logging.info("FAISS index ve dokümanlar kaydedildi.")

    def _load_index(self):
        self.index = faiss.read_index(self.db_path)
        with open(self.db_path + ".pkl", "rb") as f:
            self.documents = pickle.load(f)
        logging.info("FAISS index ve dokümanlar yüklendi.")
        
