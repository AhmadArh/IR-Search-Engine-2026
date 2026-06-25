import sqlite3

DB_PATH = "data/ir_project.db"

query_id = input("Enter query_id: ")

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("""
SELECT query_id, text
FROM queries
WHERE query_id = ?
""", (query_id,))

query = cursor.fetchone()

if not query:
    print("Query not found.")
    conn.close()
    exit()

print("Query ID:", query[0])
print("Query Text:", query[1])
print("\nRelevant Documents:")
print("-" * 50)

cursor.execute("""
SELECT q.doc_id, q.relevance, d.raw_text
FROM qrels q
JOIN documents d ON q.doc_id = d.doc_id
WHERE q.query_id = ?
ORDER BY q.relevance DESC
""", (query_id,))

rows = cursor.fetchall()

if not rows:
    print("No relevant documents found for this query.")
else:
    for doc_id, relevance, raw_text in rows:
        print("doc_id:", doc_id)
        print("relevance:", relevance)
        print("text:", raw_text)
        print("-" * 50)

conn.close()