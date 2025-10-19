#Amaçları:
#Kullanıcının sorgusunu alır
#VectorStore ile ilgili döküman chunk’larını bulur
#Bu chunk’ları context olarak prompt’a ekler
#local_llm.py içindeki modeli çağırarak cevap üretir

# app/inference.py

import logging
from app.vector_store import VectorStore
from app.local_llm import LocalLLM

logging.basicConfig(level=logging.INFO)

class InferenceEngine:
    def __init__(self):
        self.llm = LocalLLM()
        self.vector_store = VectorStore()

    def generate_answer(self, query: str) -> str:
        logging.info(f"Soru alındı: {query}")

        # 1. Vektör veritabanından ilgili dökümanları bul
        relevant_docs = self.vector_store.search(query, top_k=5)

        if not relevant_docs:
            logging.warning("İlgili döküman bulunamadı.")
            return "Bu soruya dair elimde yeterli bilgi yok."

        # 2. Context’i hazırla
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # 3. Prompt oluştur
        prompt = f"""Aşağıdaki bağlama göre soruyu yanıtla.

### Bağlam:
{context}

### Soru:
{query}

### Cevap:"""

        # 4. LLM'e gönder ve yanıt al
        answer = self.llm.ask(prompt)
        return answer.strip()
