import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

import joblib


DB_PATH = Path("data/ir_project.db")

OUTPUT_DIR = Path("models/inverted_index")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INVERTED_INDEX_PATH = OUTPUT_DIR / "inverted_index.joblib"
DOCUMENT_LENGTHS_PATH = OUTPUT_DIR / "document_lengths.joblib"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

BATCH_SIZE = 5000


def get_processed_documents_count():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT COUNT(*)
    FROM processed_documents
    """)

    count = cursor.fetchone()[0]

    conn.close()
    return count


def fetch_processed_documents(offset, limit):
    """
    نقرأ النصوص المعالجة من جدول processed_documents.

    لماذا processed_documents؟
    لأن Inverted Index يعتمد على tokens بعد preprocessing:
    lowercase, stopwords removal, lemmatization, ...
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT doc_id, processed_text
    FROM processed_documents
    ORDER BY CAST(doc_id AS INTEGER)
    LIMIT ? OFFSET ?
    """, (limit, offset))

    rows = cursor.fetchall()

    conn.close()
    return rows


def build_inverted_index():
    total_documents = get_processed_documents_count()

    print("Total processed documents:", total_documents)
    print("Batch size:", BATCH_SIZE)

    inverted_index = defaultdict(list)
    document_lengths = {}

    total_tokens = 0
    empty_documents = 0

    for offset in range(0, total_documents, BATCH_SIZE):
        rows = fetch_processed_documents(
            offset=offset,
            limit=BATCH_SIZE
        )

        for doc_id, processed_text in rows:
            if processed_text is None:
                processed_text = ""

            tokens = processed_text.split()

            document_lengths[doc_id] = len(tokens)
            total_tokens += len(tokens)

            if not tokens:
                empty_documents += 1
                continue

            term_frequencies = Counter(tokens)

            for term, frequency in term_frequencies.items():
                inverted_index[term].append((doc_id, frequency))

        processed_so_far = min(offset + BATCH_SIZE, total_documents)
        print(f"Processed documents: {processed_so_far}/{total_documents}")

    inverted_index = dict(inverted_index)

    metadata = {
        "index_type": "Explicit Inverted Index",
        "description": "Maps each term to a posting list of document IDs and term frequencies.",
        "source_table": "processed_documents",
        "documents_count": total_documents,
        "vocabulary_size": len(inverted_index),
        "total_tokens": total_tokens,
        "empty_documents": empty_documents,
        "output_files": {
            "inverted_index": str(INVERTED_INDEX_PATH),
            "document_lengths": str(DOCUMENT_LENGTHS_PATH),
            "metadata": str(METADATA_PATH)
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "This inverted index is an additional offline index. "
            "It does not modify TF-IDF, BM25, Hybrid-RRF, or existing evaluation results. "
            "Final online results must still fetch raw_text from documents table by doc_id."
        )
    }

    print("\nSaving inverted index...")
    joblib.dump(inverted_index, INVERTED_INDEX_PATH, compress=3)

    print("Saving document lengths...")
    joblib.dump(document_lengths, DOCUMENT_LENGTHS_PATH, compress=3)

    print("Saving metadata...")
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print("\nInverted index built successfully.")
    print("Vocabulary size:", metadata["vocabulary_size"])
    print("Total tokens:", metadata["total_tokens"])
    print("Empty documents:", metadata["empty_documents"])

    print("\nSaved files:")
    print("-", INVERTED_INDEX_PATH)
    print("-", DOCUMENT_LENGTHS_PATH)
    print("-", METADATA_PATH)


if __name__ == "__main__":
    build_inverted_index()