import sqlite3

conn = sqlite3.connect("logs.db")
cursor = conn.execute("SELECT * FROM logs ORDER BY timestamp DESC")

for row in cursor.fetchall():
    print(f"\n🧠 Soru: {row[1]}\n🔍 Cevap: {row[2]}\n👤 Kullanıcı: {row[3]}\n🕒 Tarih: {row[4]}")

conn.close()
