import sqlite3
import json
from pathlib import Path
from datetime import datetime

import joblib
from rank_bm25 import BM25Okapi


DB_PATH = Path("data/ir_project.db")

BM25_DIR = Path("models/bm25")
BM25_REPORTS_DIR = Path("reports/bm25")

BM25_INDEX_PATH = BM25_DIR / "index.joblib"
BM25_DOC_IDS_PATH = BM25_DIR / "doc_ids.joblib"
BM25_METADATA_PATH = BM25_REPORTS_DIR / "metadata.json"

PROCESSING_VERSION = "v1_pos_aware_lemmatization"
BATCH_SIZE = 5000

# Default BM25 parameters
# k1 controls term frequency saturation
# b controls document length normalization
K1 = 1.5
B = 0.75


def load_tokenized_documents():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT doc_id, processed_text, token_count
    FROM processed_documents
    WHERE processing_version = ?
    ORDER BY CAST(doc_id AS INTEGER)
    """, (PROCESSING_VERSION,))

    doc_ids = []
    tokenized_corpus = []

    total_tokens = 0
    empty_docs_count = 0
    min_doc_length = None
    max_doc_length = 0

    while True:
        rows = cursor.fetchmany(BATCH_SIZE)

        if not rows:
            break

        for doc_id, processed_text, token_count in rows:
            tokens = processed_text.split()

            doc_ids.append(doc_id)
            tokenized_corpus.append(tokens)

            total_tokens += token_count

            if token_count == 0:
                empty_docs_count += 1

            if min_doc_length is None or token_count < min_doc_length:
                min_doc_length = token_count

            if token_count > max_doc_length:
                max_doc_length = token_count

        print("Loaded documents:", len(doc_ids))

    conn.close()

    return {
        "doc_ids": doc_ids,
        "tokenized_corpus": tokenized_corpus,
        "total_tokens": total_tokens,
        "empty_docs_count": empty_docs_count,
        "min_doc_length": min_doc_length,
        "max_doc_length": max_doc_length
    }


def main():
    BM25_DIR.mkdir(parents=True, exist_ok=True)
    BM25_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed documents from database...")

    data = load_tokenized_documents()

    doc_ids = data["doc_ids"]
    tokenized_corpus = data["tokenized_corpus"]
    total_tokens = data["total_tokens"]
    empty_docs_count = data["empty_docs_count"]
    min_doc_length = data["min_doc_length"]
    max_doc_length = data["max_doc_length"]

    print("Documents loaded:", len(doc_ids))
    print("Empty processed documents:", empty_docs_count)
    print("Total tokens:", total_tokens)

    print("Building BM25 index...")

    bm25 = BM25Okapi(
        tokenized_corpus,
        k1=K1,
        b=B
    )

    print("Saving BM25 files...")

    joblib.dump(bm25, BM25_INDEX_PATH)
    joblib.dump(doc_ids, BM25_DOC_IDS_PATH)

    metadata = {
        "model": "BM25",
        "processing_version": PROCESSING_VERSION,
        "documents_count": len(doc_ids),
        "empty_processed_documents": empty_docs_count,
        "total_tokens": total_tokens,
        "average_document_length": total_tokens / len(doc_ids),
        "min_document_length": min_doc_length,
        "max_document_length": max_doc_length,
        "parameters": {
            "k1": K1,
            "b": B,
            "k1_meaning": "Controls term frequency saturation",
            "b_meaning": "Controls document length normalization"
        },
        "notes": [
            "BM25 is used as a lexical ranking model.",
            "Default parameters k1=1.5 and b=0.75 are used as a standard baseline.",
            "Later evaluation can compare parameter variants.",
            "TF-IDF and BM25 scores should not be directly mixed; RRF can be used later for hybrid ranking."
        ],
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    with open(BM25_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print("BM25 index built successfully.")
    print("Saved files:")
    print("-", BM25_INDEX_PATH)
    print("-", BM25_DOC_IDS_PATH)
    print("-", BM25_METADATA_PATH)


if __name__ == "__main__":
    main()