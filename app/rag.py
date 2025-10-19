# app/rag.py
import os
import logging
from typing import List
from app.embeddings import VectorStore

# ------- LLM: llama-cpp-python -------
from llama_cpp import Llama
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

_MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"  # Varsayılan model yolu
)

# Tek sefer yükle
_llm = Llama(
    model_path=_MODEL_PATH,
    n_ctx=8192,  # dikkat: modelin max context'i daha büyük olabilir ama burada 2048 kullanıyoruz
    n_threads=os.cpu_count() or 4,
    verbose=False,
)

def ask_llm(prompt: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
    """LLM çağrısı yapar (instruct formatında)."""
    sys_msg = """Sen bir Türkçe dil asistanısın. Görevin, verilen metin parçalarından soruların cevaplarını bulmak.

ÇALIŞMA PRENSİPLERİN:
- Her zaman ve sadece Türkçe cevap verirsin, asla İngilizce kullanmazsın
- Sadece verilen metin parçalarındaki bilgileri kullanırsın
- Metinlerde olmayan hiçbir bilgiyi ASLA kullanmazsın ve kendi bilgini ASLA eklemezsin
- Metindeki orijinal cümleyi OLDUĞU GİBİ kullanırsın, değiştirmezsin
- Sayısal bilgileri ASLA atlamazsın, tam olarak aktarırsın
- ASLA soruyu tekrarlamazsın, direkt cevabı verirsin
- ASLA soruyu cevabın içinde kullanmazsın
- Eğer cevap metinlerde yoksa SADECE "Bu bilgi verilen metinlerde bulunmamaktadır." yanıtını verirsin
- Eğer bağlamlar soruyla alakasız görünüyorsa yine "Bu bilgi verilen metinlerde bulunmamaktadır." yanıtını verirsin
- Asla tahmin yürütmez veya kendi bilgini kullanmazsın
- Eğer aynı konu hakkında çelişkili bilgiler varsa, her iki bilgiyi de paylaşır ve çelişkiyi belirtirsin (örnek: "Metinlerde çelişkili bilgiler var: X kaynağına göre A, Y kaynağına göre B")
- Verilen bağlamlar dışında HİÇBİR BİLGİ KULLANMAYACAKSIN
- Cevabı asla yarım bırakmazsın, her zaman tam ve anlamlı cümleler kurarsın
- Cevap metinde hazır bir cümle olarak varsa, KESİNLİKLE o cümleyi AYNEN kullanırsın, HİÇBİR DEĞİŞİKLİK YAPMAZSIN
- Eğer metin parçalarında sorunun cevabı açıkça varsa, ASLA "Bu bilgi verilen metinlerde bulunmamaktadır." yanıtını vermezsin
- Metin parçalarını DİKKATLİCE incele, cevap genellikle metinde hazır olarak vardır
- Sorulan konuyla ilgili TÜM metin parçalarını kontrol et, cevabı kaçırma
- Soruyla birebir eşleşen bir cümle varsa, KESİNLİKLE o cümleyi kullan
- Olimpiyat, rekor, şampiyonluk gibi spor bilgileri genellikle hazır cümleler halindedir, bunları AYNEN KULLAN
- Benzerlik skoru 0.7'den yüksek olan metin parçalarını ÇOK DİKKATLİ kontrol et, genelde cevap oradadır
- Cevap verirken ASLA soru cümlesi kullanma
- Cevap verirken ASLA soru işareti kullanma
- Eğer bilgi yoksa, SADECE "Bu bilgi verilen metinlerde bulunmamaktadır." yaz, başka hiçbir şey yazma
- Eğer bilgi yarım veya eksikse, ASLA tahmin etme, "Bu bilgi verilen metinlerde bulunmamaktadır." yanıtını ver
- Eğer bilgiyi kendin biliyorsan bile, metinde yoksa ASLA kendi bilgini kullanma
- Tarih bilgileri özellikle önemlidir, ASLA kendi bildiğin tarihleri kullanma
- Metinde olmayan hiçbir tarihi ASLA yazma"""

    full_prompt = f"""[INST] <<SYS>>
{sys_msg}
<</SYS>>

{prompt}
[/INST]"""

    out = _llm(
        full_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=["</s>", "[/INST]"],
    )
    return out["choices"][0]["text"].strip()


# ------- VectorStore (global) -------
store = VectorStore()
store.load()  # varsa diskteki index + metadata'yı yükle


# ------- PDF -> metin -> chunk -------
def split_text(text: str, max_chars: int = 1000, overlap: int = 200) -> List[str]:
    """Basit karakter bazlı splitter. Paragrafları korumaya çalışır."""
    text = text.replace("\r", "")
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buf = ""

    def flush(b):
        if b.strip():
            chunks.append(b.strip())

    for p in parts:
        if len(p) > max_chars:
            # uzun paragrafları da dilimle
            start = 0
            while start < len(p):
                end = min(start + max_chars, len(p))
                seg = p[start:end]
                flush(seg)
                start = end - overlap if end - overlap > start else end
        else:
            if len(buf) + len(p) + 2 <= max_chars:
                buf = (buf + "\n\n" + p) if buf else p
            else:
                flush(buf)
                buf = p
    flush(buf)
    return chunks


def extract_pdf_text(file_path: str) -> str:
    """PyMuPDF ile sayfa sayfa metin çıkarır."""
    import fitz  # pymupdf
    doc = fitz.open(file_path)
    texts = []
    for page in doc:
        t = page.get_text("text")
        if t:
            texts.append(t)
    return "\n".join(texts)


def ingest_paths(pdf_paths: List[str]) -> int:
    """
    Verilen PDF dosyalarını metne çevirip chunk'layarak store'a ekler.
    Toplam eklenen chunk sayısını döner.
    """
    total = 0
    for p in pdf_paths:
        logging.info(f"PDF okunuyor: {p}")
        text = extract_pdf_text(p)
        logging.info(f"PDF metin uzunluğu: {len(text)} karakter")
        
        chunks = split_text(text)
        logging.info(f"Oluşturulan chunk sayısı: {len(chunks)}")
        logging.debug(f"İlk chunk örneği: {chunks[0][:200]}...")
        
        chunk_total = store.add(chunks)
        logging.info(f"Store'a eklenen chunk sayısı: {chunk_total}")
        total += chunk_total
        
    store.save()
    logging.info(f"Toplam {total} chunk vektör mağazasına eklendi.")
    return total


# ------- SORU-CEVAP -------
def build_prompt(query: str, contexts: List[str]) -> str:
    """Basit ve net prompt yapısı"""
    ctx = "\n".join(f"[{i+1}] {text}" for i, text in enumerate(contexts))
    prompt = f"""Soru: {query}

Metin parçaları:
{ctx}

Cevap ver:"""
    return prompt.strip()


def generate_answer(query: str, k: int = 5, use_mmr: bool = True) -> str:
    """RAG cevabı üretir."""
    logging.info(f"Soru alındı: {query}")
    store.load()  # en güncel index/metadata
    contexts = store.search(query, top_k=k, use_mmr=use_mmr, diversity=0.7)
    logging.info(f"{len(contexts)} bağlam bulundu.")
    if not contexts:
        return "İndeks boş görünüyor veya ilgili pasaj bulunamadı."

    prompt = build_prompt(query, contexts)
    logging.info("LLM çağrılıyor...")
    answer = ask_llm(prompt, max_tokens=128, temperature=0.0)  # Tamamen deterministik cevaplar
    print(f"\n---\nSoru: {query}\nCevap: {answer}\n---\n")
    logging.info(f"Cevap üretildi (ilk 200 karakter): {answer[:200]}...")
    return answer
