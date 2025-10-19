# app/document_processor.py
# PDF metin çıkarımı + akıllı parçalama (overlap'lı)

from __future__ import annotations
import os
import re
from typing import Iterable, List

try:
    import fitz  # PyMuPDF
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "PyMuPDF gerekli. Kurulum:  pip install pymupdf"
    ) from e


def _clean_text(txt: str) -> str:
    # Boşlukları normalize et, kopuk kelimeleri, çoklu boşluk/linebreakleri düzelt
    txt = txt.replace("\u00ad", "")  # soft hyphen
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = txt.strip()
    return txt


def load_pdf_text(pdf_path: str) -> str:
    """PyMuPDF ile sayfa sayfa metin çıkarır (layout-aware)."""
    doc = fitz.open(pdf_path)
    parts: List[str] = []
    for page in doc:
        # 'text' yerine 'blocks' ile daha düzenli sonuç alınabiliyor;
        # ancak burada performans için basit kullanıyoruz.
        text = page.get_text("text")
        parts.append(text)
    doc.close()
    return _clean_text("\n".join(parts))


def _split_sentences(text: str) -> List[str]:
    # Nokta/soru/ünlem ve satır sonlarına göre kabaca cümlelere ayır
    pieces = re.split(r"(?<=[\.\?\!])\s+|\n+", text)
    return [p.strip() for p in pieces if p and p.strip()]


def split_text(
    text: str,
    chunk_size: int = 900,      # ~ yakl. 150–200 token
    chunk_overlap: int = 150,   # bağlam için overlap
) -> List[str]:
    """Cümle bazlı, overlap'lı parçalara böler."""
    if not text:
        return []

    sents = _split_sentences(text)
    chunks: List[str] = []

    buf: List[str] = []
    curr_len = 0

    def flush():
        nonlocal buf, curr_len
        if buf:
            chunk = _clean_text(" ".join(buf))
            if chunk:
                chunks.append(chunk)
        buf = []
        curr_len = 0

    i = 0
    while i < len(sents):
        s = sents[i]
        s_len = len(s)

        if curr_len + s_len + 1 <= chunk_size:
            buf.append(s)
            curr_len += s_len + 1
            i += 1
        else:
            # flush et ve overlap kadar geri al
            flush()
            if chunk_overlap > 0:
                # geri doğru topla
                back = []
                j = i - 1
                back_len = 0
                while j >= 0 and back_len + len(sents[j]) + 1 <= chunk_overlap:
                    back.append(sents[j])
                    back_len += len(sents[j]) + 1
                    j -= 1
                # overlap’ı yeniden başlığa koy
                for t in reversed(back):
                    buf.append(t)
                    curr_len += len(t) + 1
            # aynı cümleyi tekrar değerlendirmek için i'yi değiştirmiyoruz

    flush()
    return chunks


class DocumentProcessor:
    """PDF yol(lar)ını alır, metni çıkarır ve parçalara böler."""

    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process(self, file_paths: Iterable[str]) -> List[str]:
        all_chunks: List[str] = []
        for path in file_paths:
            if not os.path.exists(path):
                print(f"[DocumentProcessor] Uyarı: Dosya yok -> {path}")
                continue
            if not path.lower().endswith(".pdf"):
                print(f"[DocumentProcessor] Uyarı: PDF değil -> {path}")
                continue

            text = load_pdf_text(path)
            if not text:
                print(f"[DocumentProcessor] Uyarı: Metin çıkmadı -> {path}")
                continue

            chunks = split_text(text, self.chunk_size, self.chunk_overlap)
            all_chunks.extend(chunks)

        # Basit deduplikasyon (çok benzer tekrarların önüne geçmek için)
        seen = set()
        unique_chunks: List[str] = []
        for ch in all_chunks:
            key = ch[:200]  # hızlılık için ilk 200 karakterle anahtar
            if key not in seen:
                seen.add(key)
                unique_chunks.append(ch)

        return unique_chunks


__all__ = ["DocumentProcessor", "load_pdf_text", "split_text"]
