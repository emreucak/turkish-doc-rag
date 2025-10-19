# app/local_llm.py

import logging
from llama_cpp import Llama

# Mistral GGUF model dosya yolu
MODEL_PATH = "models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"

# Logger ayarları
logging.basicConfig(level=logging.INFO)
logging.info(f"Yükleniyor: {MODEL_PATH}")

# LLM modelini başlat
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,            # max token başına bağlam uzunluğu
    n_threads=8            # CPU çekirdeği kadar ayarla (sistemine göre değiştir)
)

logging.info("Model başarıyla yüklendi.")

def generate_completion(prompt: str) -> str:
    output = llm(
        prompt=prompt,
        max_tokens=512,
        temperature=0.7,
        stop=["</s>", "User:", "Assistant:"]
    )
    return output["choices"][0]["text"].strip()
