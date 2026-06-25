import sys
import sqlite3
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parents[1]))

from services.preprocessing_service import PreprocessingService


DB_PATH = "data/ir_project.db"
BATCH_SIZE = 5000

# أول مرة فقط اجعلها True لإعادة بناء الجداول من الصفر
# بعد الانتهاء اجعلها False
FORCE_REPROCESS = False

PROCESSING_VERSION = "v1_pos_aware_lemmatization"

PREPROCESSING_STEPS = [
    "lowercase",
    "remove_urls",
    "remove_numbers",
    "remove_punctuation",
    "tokenization",
    "remove_stopwords",
    "pos_aware_lemmatization",
    "stemming_disabled"
]


def reset_processed_tables(conn):
    cursor = conn.cursor()

    cursor.execute("DROP TABLE IF EXISTS processed_documents")
    cursor.execute("DROP TABLE IF EXISTS processed_queries")
    cursor.execute("DROP TABLE IF EXISTS preprocessing_metadata")

    conn.commit()

    print("Old processed tables deleted.")


def create_processed_tables(conn):
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS processed_documents (
        doc_id TEXT PRIMARY KEY,
        processed_text TEXT NOT NULL,
        token_count INTEGER NOT NULL,
        processing_version TEXT NOT NULL,
        FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS processed_queries (
        query_id TEXT PRIMARY KEY,
        processed_text TEXT NOT NULL,
        token_count INTEGER NOT NULL,
        processing_version TEXT NOT NULL,
        FOREIGN KEY (query_id) REFERENCES queries(query_id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS preprocessing_metadata (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        processing_version TEXT NOT NULL,
        step_name TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    conn.commit()


def save_preprocessing_metadata(conn):
    cursor = conn.cursor()

    # منع تكرار نفس خطوات المعالجة عند إعادة تشغيل السكريبت
    cursor.execute("""
    DELETE FROM preprocessing_metadata
    WHERE processing_version = ?
    """, (PROCESSING_VERSION,))

    created_at = datetime.now().isoformat(timespec="seconds")

    batch = [
        (PROCESSING_VERSION, step, created_at)
        for step in PREPROCESSING_STEPS
    ]

    cursor.executemany("""
    INSERT INTO preprocessing_metadata (
        processing_version,
        step_name,
        created_at
    )
    VALUES (?, ?, ?)
    """, batch)

    conn.commit()

    print("Preprocessing metadata saved.")


def process_documents(conn, preprocessor):
    read_cursor = conn.cursor()
    write_cursor = conn.cursor()

    if FORCE_REPROCESS:
        read_cursor.execute("""
        SELECT doc_id, raw_text
        FROM documents
        """)
    else:
        read_cursor.execute("""
        SELECT d.doc_id, d.raw_text
        FROM documents d
        LEFT JOIN processed_documents p ON d.doc_id = p.doc_id
        WHERE p.doc_id IS NULL
        """)

    total_processed = 0

    while True:
        rows = read_cursor.fetchmany(BATCH_SIZE)

        if not rows:
            break

        batch = []

        for doc_id, raw_text in rows:
            processed_text = preprocessor.preprocess(raw_text)
            token_count = len(processed_text.split())

            batch.append((
                doc_id,
                processed_text,
                token_count,
                PROCESSING_VERSION
            ))

        write_cursor.executemany("""
        INSERT OR REPLACE INTO processed_documents (
            doc_id,
            processed_text,
            token_count,
            processing_version
        )
        VALUES (?, ?, ?, ?)
        """, batch)

        conn.commit()

        total_processed += len(batch)
        print(f"Processed documents: {total_processed}")

    print("Documents processing finished.")


def process_queries(conn, preprocessor):
    cursor = conn.cursor()

    cursor.execute("""
    SELECT query_id, text
    FROM queries
    """)

    rows = cursor.fetchall()
    batch = []

    for query_id, text in rows:
        processed_text = preprocessor.preprocess(text)
        token_count = len(processed_text.split())

        batch.append((
            query_id,
            processed_text,
            token_count,
            PROCESSING_VERSION
        ))

    cursor.executemany("""
    INSERT OR REPLACE INTO processed_queries (
        query_id,
        processed_text,
        token_count,
        processing_version
    )
    VALUES (?, ?, ?, ?)
    """, batch)

    conn.commit()

    print(f"Processed queries: {len(batch)}")


def main():
    print("Opening database...")
    conn = sqlite3.connect(DB_PATH)

    # تحسين سرعة الكتابة
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    if FORCE_REPROCESS:
        print("Resetting processed tables...")
        reset_processed_tables(conn)

    print("Creating processed tables...")
    create_processed_tables(conn)

    print("Saving preprocessing metadata...")
    save_preprocessing_metadata(conn)

    print("Initializing preprocessing service...")
    preprocessor = PreprocessingService(use_stemming=False)

    print("Processing all documents...")
    process_documents(conn, preprocessor)

    print("Processing all queries...")
    process_queries(conn, preprocessor)

    conn.close()

    print("All texts processed successfully.")


if __name__ == "__main__":
    main()