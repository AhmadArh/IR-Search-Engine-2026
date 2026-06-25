import sqlite3

DB_PATH = "data/ir_project.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("===== Sample Documents =====")
cursor.execute("""
SELECT doc_id, raw_text
FROM documents
LIMIT 10
""")

for doc_id, raw_text in cursor.fetchall():
    print("doc_id:", doc_id)
    print("text:", raw_text)
    print("-" * 50)


print("\n===== Sample Queries =====")
cursor.execute("""
SELECT query_id, text
FROM queries
LIMIT 10
""")

for query_id, text in cursor.fetchall():
    print("query_id:", query_id)
    print("text:", text)
    print("-" * 50)


print("\n===== Sample Qrels =====")
cursor.execute("""
SELECT query_id, doc_id, relevance
FROM qrels
LIMIT 10
""")

for query_id, doc_id, relevance in cursor.fetchall():
    print("query_id:", query_id)
    print("doc_id:", doc_id)
    print("relevance:", relevance)
    print("-" * 50)

conn.close()