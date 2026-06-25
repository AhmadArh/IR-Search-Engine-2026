import sqlite3

DB_PATH = "data/ir_project.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM documents")
print("Raw documents count:", cursor.fetchone()[0])

cursor.execute("SELECT COUNT(*) FROM processed_documents")
print("Processed documents count:", cursor.fetchone()[0])

cursor.execute("SELECT COUNT(*) FROM queries")
print("Raw queries count:", cursor.fetchone()[0])

cursor.execute("SELECT COUNT(*) FROM processed_queries")
print("Processed queries count:", cursor.fetchone()[0])

cursor.execute("""
SELECT d.doc_id, d.raw_text, p.processed_text
FROM documents d
LEFT JOIN processed_documents p ON d.doc_id = p.doc_id
LIMIT 1
""")

row = cursor.fetchone()

print("\nSample:")
print("doc_id:", row[0])
print("raw_text:", row[1])
print("processed_text:", row[2])

conn.close()