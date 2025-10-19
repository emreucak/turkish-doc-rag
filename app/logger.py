# app/logger.py
import sqlite3
import os

DB_PATH = "logs.db"

def init_db():
    """Veritabanı yoksa oluştur."""
    if not os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                question TEXT,
                answer TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()

# Uygulama başlarken DB'yi hazırla
init_db()

def log_question_answer(question=None, answer=None, user_id=None, limit=None):
    """Soru-cevap kaydet ve/veya son kayıtları getir."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Eğer kayıt yapılacaksa
    if question and answer:
        c.execute(
            "INSERT INTO logs (user_id, question, answer) VALUES (?, ?, ?)",
            (user_id or "web_user", question, answer)
        )
        conn.commit()

    # Limit varsa sadece o kadar kayıt getir
    if limit:
        c.execute("SELECT * FROM logs ORDER BY timestamp DESC LIMIT ?", (limit,))
    else:
        c.execute("SELECT * FROM logs ORDER BY timestamp DESC")

    rows = c.fetchall()
    conn.close()
    return rows
