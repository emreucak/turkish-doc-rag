# webui.py
import gradio as gr
import os
import socket

from app.rag import generate_answer, ingest_paths

# -------- Soru-Cevap callback --------
def on_ask(question: str) -> str:
    if not question.strip():
        return "⚠️ Soru giriniz."
    try:
        ans = generate_answer(question, k=5, use_mmr=True)
        return ans
    except Exception as e:
        return f"Hata: {e}"

# -------- PDF yükleme callback --------
def on_upload(files):
    if not files:
        return "⚠️ Dosya yüklenmedi."
    paths = [f.name for f in files]
    try:
        added = ingest_paths(paths)
        return f"✅ {len(paths)} PDF işlendi, toplam {added} chunk eklendi."
    except Exception as e:
        return f"❌ Yükleme hatası: {e}"

# -------- UI --------
with gr.Blocks(title="Notebook-LLM RAG") as demo:
    gr.Markdown("## 📘 Notebook-LLM: PDF Destekli Soru-Cevap")

    with gr.Tab("Soru Sor"):
        inp = gr.Textbox(label="Sorunuz")
        out = gr.Textbox(label="Cevap")
        btn = gr.Button("Gönder")
        btn.click(fn=on_ask, inputs=inp, outputs=out)

    with gr.Tab("PDF Yükle"):
        file_upload = gr.File(
            label="📂 PDF Yükle",
            type="filepath",
            file_types=[".pdf"],
            file_count="multiple"
        )
        up_out = gr.Textbox(label="Durum")
        file_upload.upload(fn=on_upload, inputs=file_upload, outputs=up_out)

def find_free_port(start_port=7860):
    """Boş port bul"""
    while start_port < 9000:  # 7860-9000 arası dene
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("0.0.0.0", start_port))
            sock.close()
            return start_port
        except OSError:
            start_port += 1
    raise OSError("Kullanılabilir port bulunamadı!")

# Boş port bul ve uygulamayı başlat
free_port = find_free_port()
print(f"\n🚀 Web arayüzü başlatılıyor... Port: {free_port}")
demo.launch(
    server_name="0.0.0.0",
    server_port=free_port,
    share=False,
    show_error=True,
    quiet=True
)
