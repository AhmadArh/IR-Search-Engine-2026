import sqlite3

DB_PATH = "data/ir_project.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("===== Counts =====")

cursor.execute("SELECT COUNT(*) FROM processed_documents")
print("Processed documents count:", cursor.fetchone()[0])

cursor.execute("SELECT COUNT(*) FROM processed_queries")
print("Processed queries count:", cursor.fetchone()[0])


print("\n===== Sample Processed Document =====")

cursor.execute("""
SELECT doc_id, processed_text, token_count, processing_version
FROM processed_documents
LIMIT 1
""")

doc = cursor.fetchone()

print("doc_id:", doc[0])
print("processed_text:", doc[1])
print("token_count from DB:", doc[2])
print("token_count calculated:", len(doc[1].split()))
print("processing_version:", doc[3])


print("\n===== Sample Processed Query =====")

cursor.execute("""
SELECT query_id, processed_text, token_count, processing_version
FROM processed_queries
LIMIT 1
""")

query = cursor.fetchone()

print("query_id:", query[0])
print("processed_text:", query[1])
print("token_count from DB:", query[2])
print("token_count calculated:", len(query[1].split()))
print("processing_version:", query[3])


print("\n===== Processing Versions =====")

cursor.execute("""
SELECT processing_version, COUNT(*)
FROM processed_documents
GROUP BY processing_version
""")

for version, count in cursor.fetchall():
    print("documents version:", version, "| count:", count)

cursor.execute("""
SELECT processing_version, COUNT(*)
FROM processed_queries
GROUP BY processing_version
""")

for version, count in cursor.fetchall():
    print("queries version:", version, "| count:", count)


print("\n===== Metadata Steps =====")

cursor.execute("""
SELECT processing_version, step_name, created_at
FROM preprocessing_metadata
ORDER BY id
""")

metadata_rows = cursor.fetchall()

for version, step, created_at in metadata_rows:
    print(version, "|", step, "|", created_at)

print("\nMetadata steps count:", len(metadata_rows))


print("\n===== Empty Processed Documents Check =====")

cursor.execute("""
SELECT COUNT(*)
FROM processed_documents
WHERE token_count = 0
""")

print("Empty processed documents:", cursor.fetchone()[0])

conn.close()