import sqlite3
from pathlib import Path
import ir_datasets

DATASET_NAME = "beir/quora/test"
DB_PATH = Path("data/ir_project.db")


def create_tables(conn):
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        raw_text TEXT NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS queries (
        query_id TEXT PRIMARY KEY,
        text TEXT NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS qrels (
        query_id TEXT NOT NULL,
        doc_id TEXT NOT NULL,
        relevance INTEGER NOT NULL,
        iteration TEXT,
        PRIMARY KEY (query_id, doc_id)
    )
    """)

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_qrels_query_id ON qrels(query_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_qrels_doc_id ON qrels(doc_id)")

    conn.commit()


def insert_documents(conn, dataset):
    cursor = conn.cursor()
    batch = []
    count = 0

    for doc in dataset.docs_iter():
        batch.append((doc.doc_id, doc.text))
        count += 1

        if len(batch) >= 5000:
            cursor.executemany("""
            INSERT OR REPLACE INTO documents (doc_id, raw_text)
            VALUES (?, ?)
            """, batch)
            conn.commit()
            batch = []
            print(f"Inserted documents: {count}")

    if batch:
        cursor.executemany("""
        INSERT OR REPLACE INTO documents (doc_id, raw_text)
        VALUES (?, ?)
        """, batch)
        conn.commit()

    print(f"Documents finished: {count}")


def insert_queries(conn, dataset):
    cursor = conn.cursor()
    batch = []

    for query in dataset.queries_iter():
        batch.append((query.query_id, query.text))

    cursor.executemany("""
    INSERT OR REPLACE INTO queries (query_id, text)
    VALUES (?, ?)
    """, batch)

    conn.commit()
    print(f"Queries inserted: {len(batch)}")


def insert_qrels(conn, dataset):
    cursor = conn.cursor()
    batch = []

    for qrel in dataset.qrels_iter():
        batch.append((
            qrel.query_id,
            qrel.doc_id,
            qrel.relevance,
            getattr(qrel, "iteration", "")
        ))

    cursor.executemany("""
    INSERT OR REPLACE INTO qrels (query_id, doc_id, relevance, iteration)
    VALUES (?, ?, ?, ?)
    """, batch)

    conn.commit()
    print(f"Qrels inserted: {len(batch)}")


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    dataset = ir_datasets.load(DATASET_NAME)

    print("Opening database...")
    conn = sqlite3.connect(DB_PATH)

    print("Creating tables...")
    create_tables(conn)

    print("Inserting all raw documents...")
    insert_documents(conn, dataset)

    print("Inserting queries...")
    insert_queries(conn, dataset)

    print("Inserting qrels...")
    insert_qrels(conn, dataset)

    conn.close()
    print("Database build completed successfully.")


if __name__ == "__main__":
    main()