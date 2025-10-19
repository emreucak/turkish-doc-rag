from app.rag import generate_answer
from app.logger import log_question_answer

if __name__ == "__main__":
    print("\n💬 Soru-Cevap Sistemi (RAG + Lokal LLM)")
    while True:
        query = input("\n🧠 Soru: ")
        if query.lower() in ["exit", "çık", "q"]:
            break
        try:
            response = generate_answer(query)
            print("\n🔍 Cevap:\n", response)
        except Exception as e:
            print("⚠️ Hata:", e)

        log_question_answer(query, response, user_id="web_user_123")
