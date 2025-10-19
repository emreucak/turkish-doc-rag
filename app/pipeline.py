import sys
import os
from app.embeddings import VectorStore
from app.document_parser import load_pdf_text, split_text

def ingest(file_paths):
    """Verilen PDF dosyalarını okuyup FAISS index'e ekler."""
    store = VectorStore()
    for file_path in file_paths:
        print(f"📄 Yükleniyor: {file_path}")
        text = load_pdf_text(file_path)
        chunks = split_text(text)
        store.add(chunks)
    store.save()
    print("✅ Vektörler FAISS index'e kaydedildi.")

if __name__ == "__main__":
    # Terminalden çalıştırma desteği
    paths = sys.argv[1:]
    if not paths:
        print("❌ PDF dosya yollarını komut satırından verin.")
        sys.exit(1)
    ingest(paths)
