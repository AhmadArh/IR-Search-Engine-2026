import sqlite3

DB_PATH = "data/ir_project.db"

doc_id = input("Enter doc_id: ")

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("""
SELECT doc_id, raw_text
FROM documents
WHERE doc_id = ?
""", (doc_id,))

row = cursor.fetchone()

if row:
    print("doc_id:", row[0])
    print("raw_text:", row[1])
else:
    print("Document not found.")

conn.close()