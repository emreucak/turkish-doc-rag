# app/embeddings.py
import os
import json
import faiss
import logging
import numpy as np
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer


class VectorStore:
    """
    FAISS + SBERT tabanlı basit vektör mağazası.
    - Index ve metadata diske kaydedilir.
    - MMR destekli arama (çeşitlilik için).
    """

    def __init__(self, model_name: str = "dbmdz/bert-base-turkish-cased"):
        """
        Vector Store initialization with Turkish optimized model
        Default: dbmdz/bert-base-turkish-cased (Türkçe için optimize edilmiş BERT)
        """
        try:
            self.model = SentenceTransformer(model_name)
            logging.info(f"Embedding model loaded: {model_name}")
        except Exception as e:
            logging.error(f"Error loading embedding model: {e}")
            # Fallback to default model if Turkish model fails
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            logging.warning("Fallback to default model: all-MiniLM-L6-v2")
        self.index: Optional[faiss.Index] = None
        self.metadata: Dict[int, str] = {}
        os.makedirs("vector_store", exist_ok=True)
        self.index_path = os.path.join("vector_store", "vector.index")
        self.meta_path = os.path.join("vector_store", "metadata.json")

    # ---------- Kalıcılık ----------
    def save(self) -> None:
        if self.index is None:
            return
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False)

    def load(self) -> None:
        if os.path.exists(self.index_path):
            try:
                self.index = faiss.read_index(self.index_path)
            except Exception:
                self.index = None
        if self.index is None:
            dim = self.model.get_sentence_embedding_dimension()
            # L2 yerine Inner Product (kosinüs benzerliği) kullanalım
            self.index = faiss.IndexFlatIP(dim)  # IP = Inner Product

        if os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    self.metadata = {int(k): v for k, v in meta.items()}
            except Exception:
                self.metadata = {}
        else:
            self.metadata = {}

    # ---------- Ekleme ----------
    def add(self, texts: List[str]) -> int:
        if not texts:
            return 0
        logging.info(f"{len(texts)} adet text vektörleştiriliyor...")
        vecs = self.model.encode(texts, show_progress_bar=False)
        vecs = np.array(vecs, dtype=np.float32)
        # Normalize vectors for cosine similarity
        faiss.normalize_L2(vecs)

        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])

        start = self.index.ntotal
        self.index.add(vecs)

        for i, t in enumerate(texts):
            self.metadata[start + i] = t
        logging.info(f"{len(texts)} adet text index'e eklendi.")
        return len(texts)

    # ---------- Arama ----------
    def search(
        self,
        query: str,
        top_k: int = 5,
        use_mmr: bool = True,
        diversity: float = 0.7,
        fetch_k: Optional[int] = None,
        min_similarity: float = 0.1  # En düşük benzerlik eşiği (maksimum eşleşme için)
    ) -> List[str]:
        """
        Semantic search with improved Turkish support and relevance checks
        Args:
            query: Arama sorgusu
            top_k: Döndürülecek sonuç sayısı
            use_mmr: Maximum Marginal Relevance kullan
            diversity: MMR çeşitlilik skoru (0-1)
            fetch_k: MMR için kaç sonuç değerlendirilsin
            min_similarity: Minimum benzerlik skoru (0-1)
        """
        logging.info(f"Searching for query: {query}")
        
        if self.index is None or self.index.ntotal == 0:
            logging.warning("Index boş veya yüklenmemiş")
            return []

        if fetch_k is None:
            fetch_k = max(top_k * 5, top_k + 10) if use_mmr else top_k  # Çok daha fazla aday değerlendir

        q_vec = self.model.encode([query], show_progress_bar=False)
        q_vec = np.array(q_vec, dtype=np.float32)
        # Normalize query vector
        faiss.normalize_L2(q_vec)
        distances, indices = self.index.search(q_vec, fetch_k)
        
        # Inner Product zaten kosinüs benzerliği veriyor (-1 ile 1 arası)
        similarities = distances[0]  # IP kullandığımız için direkt benzerlik skoru
        
        # Minimum benzerlik skorunu geçen sonuçları filtrele
        filtered_indices = []
        filtered_texts = []
        
        for idx, sim in zip(indices[0], similarities):
            idx = int(idx)
            if idx in self.metadata:
                text = self.metadata[idx]
                logging.info(f"Potansiyel eşleşme: sim={sim:.3f}")
                logging.info(f"Text: {text[:200]}...")
                
                if sim >= min_similarity:
                    filtered_indices.append(idx)
                    filtered_texts.append(text)
                    logging.info(f"✓ Eşleşme kabul edildi (sim={sim:.3f})")
                else:
                    logging.info(f"✗ Eşleşme reddedildi (sim={sim:.3f} < {min_similarity})")

        if not filtered_texts:
            logging.warning("No relevant matches found above similarity threshold")
            return []

        if not use_mmr or len(filtered_texts) <= top_k:
            logging.info(f"Returning {len(filtered_texts)} results without MMR")
            return filtered_texts[:top_k]

        # ---- MMR with filtered results ----
        logging.info("Applying MMR diversification")
        cand_vecs = self.model.encode(filtered_texts, show_progress_bar=False)
        cand_vecs = np.array(cand_vecs, dtype=np.float32)

        def _norm(x):
            n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
            return x / n

        qn = _norm(q_vec)
        vn = _norm(cand_vecs)

        selected: List[int] = []
        sim_to_q = (vn @ qn.T).squeeze(-1)
        first = int(np.argmax(sim_to_q))
        selected.append(first)

        while len(selected) < min(top_k, len(filtered_texts)):
            remaining = [i for i in range(len(filtered_texts)) if i not in selected]
            mmr_scores = []
            for i in remaining:
                sim_i_q = sim_to_q[i]
                sim_i_S = 0.0
                if selected:
                    sim_i_selected = vn[i] @ vn[selected].T
                    sim_i_S = float(np.max(sim_i_selected))
                mmr = diversity * sim_i_q - (1.0 - diversity) * sim_i_S
                mmr_scores.append((i, mmr))
            next_idx = sorted(mmr_scores, key=lambda x: x[1], reverse=True)[0][0]
            selected.append(next_idx)

        return [filtered_texts[i] for i in selected]
