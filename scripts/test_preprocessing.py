import sqlite3
from services.preprocessing_service import PreprocessingService

DB_PATH = "data/ir_project.db"

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("""
SELECT doc_id, raw_text
FROM documents
LIMIT 1
""")

doc_id, raw_text = cursor.fetchone()

preprocessor = PreprocessingService()
processed_text = preprocessor.preprocess(raw_text)

print("Document ID:", doc_id)
print("Raw Text:")
print(raw_text)

print("\nProcessed Text:")
print(processed_text)

conn.close()