import sqlite3

DB_PATH = "data/ir_project.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM documents")
print("Documents count:", cursor.fetchone()[0])

cursor.execute("SELECT COUNT(*) FROM queries")
print("Queries count:", cursor.fetchone()[0])

cursor.execute("SELECT COUNT(*) FROM qrels")
print("Qrels count:", cursor.fetchone()[0])

cursor.execute("""
SELECT doc_id, substr(raw_text, 1, 300)
FROM documents
LIMIT 1
""")
doc = cursor.fetchone()

print("\nSample document:")
print("doc_id:", doc[0])
print("raw_text:", doc[1])

cursor.execute("""
SELECT query_id, text
FROM queries
LIMIT 1
""")
query = cursor.fetchone()

print("\nSample query:")
print("query_id:", query[0])
print("text:", query[1])

cursor.execute("""
SELECT query_id, doc_id, relevance
FROM qrels
LIMIT 1
""")
qrel = cursor.fetchone()

print("\nSample qrel:")
print("query_id:", qrel[0])
print("doc_id:", qrel[1])
print("relevance:", qrel[2])

conn.close()