# app/database.py

import sqlite3
from datetime import datetime

class Database:
    def __init__(self, db_path="logs.db"):
        self.conn = sqlite3.connect(db_path)
        self.create_table()

    def create_table(self):
        query = """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            question TEXT,
            answer TEXT,
            timestamp TEXT
        )
        """
        self.conn.execute(query)
        self.conn.commit()

    def log_interaction(self, user_id: str, question: str, answer: str):
        timestamp = datetime.utcnow().isoformat()
        query = """
        INSERT INTO logs (user_id, question, answer, timestamp)
        VALUES (?, ?, ?, ?)
        """
        self.conn.execute(query, (user_id, question, answer, timestamp))
        self.conn.commit()

    def get_logs(self, limit=100):
        query = "SELECT * FROM logs ORDER BY timestamp DESC LIMIT ?"
        cursor = self.conn.execute(query, (limit,))
        return cursor.fetchall()

    def close(self):
        self.conn.close()
