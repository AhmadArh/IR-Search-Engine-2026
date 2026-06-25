import json
import sqlite3
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


DB_PATH = Path("data/ir_project.db")

OUTPUT_DIR = Path("models/embeddings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_PATH = OUTPUT_DIR / "document_embeddings.dat"
FAISS_INDEX_PATH = OUTPUT_DIR / "faiss.index"
DOC_IDS_PATH = OUTPUT_DIR / "embedding_doc_ids.joblib"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# تجربة أولية فقط
MAX_DOCS = None

DB_BATCH_SIZE = 5000
ENCODE_BATCH_SIZE = 128
FAISS_ADD_BATCH_SIZE = 20000


def get_documents_count():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM documents")
    count = cursor.fetchone()[0]

    conn.close()

    if MAX_DOCS is not None:
        count = min(count, MAX_DOCS)

    return count


def fetch_documents(offset, limit):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT doc_id, raw_text
    FROM documents
    ORDER BY CAST(doc_id AS INTEGER)
    LIMIT ? OFFSET ?
    """, (limit, offset))

    rows = cursor.fetchall()
    conn.close()

    return rows


def main():
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    embedding_dim = model.get_sentence_embedding_dimension()
    total_documents = get_documents_count()

    print("Embedding model:", MODEL_NAME)
    print("Embedding dimension:", embedding_dim)
    print("Documents to embed:", total_documents)
    print("MAX_DOCS:", MAX_DOCS)

    embeddings = np.memmap(
        EMBEDDINGS_PATH,
        dtype="float32",
        mode="w+",
        shape=(total_documents, embedding_dim)
    )

    doc_ids = []
    current_index = 0

    for offset in range(0, total_documents, DB_BATCH_SIZE):
        limit = min(DB_BATCH_SIZE, total_documents - offset)

        rows = fetch_documents(offset=offset, limit=limit)

        batch_doc_ids = []
        batch_texts = []

        for doc_id, raw_text in rows:
            batch_doc_ids.append(doc_id)
            batch_texts.append(raw_text if raw_text is not None else "")

        batch_embeddings = model.encode(
            batch_texts,
            batch_size=ENCODE_BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        batch_size = len(batch_doc_ids)

        embeddings[current_index:current_index + batch_size] = batch_embeddings
        doc_ids.extend(batch_doc_ids)

        current_index += batch_size
        embeddings.flush()

        print(f"Embedded documents: {current_index}/{total_documents}")

    print("\nSaving doc_ids...")
    joblib.dump(doc_ids, DOC_IDS_PATH)

    print("\nBuilding FAISS index...")

    index = faiss.IndexFlatIP(embedding_dim)

    readonly_embeddings = np.memmap(
        EMBEDDINGS_PATH,
        dtype="float32",
        mode="r",
        shape=(total_documents, embedding_dim)
    )

    for start in range(0, total_documents, FAISS_ADD_BATCH_SIZE):
        end = min(start + FAISS_ADD_BATCH_SIZE, total_documents)

        vectors = np.asarray(
            readonly_embeddings[start:end],
            dtype="float32"
        )

        index.add(vectors)

        print(f"Added vectors to FAISS: {end}/{total_documents}")

    print("\nSaving FAISS index...")
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    metadata = {
        "index_type": "Embedding Vector Index",
        "vector_store": "FAISS",
        "faiss_index_type": "IndexFlatIP",
        "similarity": "cosine_similarity_via_normalized_inner_product",
        "embedding_model": MODEL_NAME,
        "embedding_dimension": embedding_dim,
        "source_table": "documents",
        "source_column": "raw_text",
        "documents_count": total_documents,
        "max_docs": MAX_DOCS,
        "normalized_embeddings": True,
        "output_files": {
            "embeddings": str(EMBEDDINGS_PATH),
            "faiss_index": str(FAISS_INDEX_PATH),
            "doc_ids": str(DOC_IDS_PATH),
            "metadata": str(METADATA_PATH)
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Embedding index is built from original raw_text. "
            "Online search returns doc_ids, then raw_text is fetched from database."
        )
    }

    print("\nSaving metadata...")
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print("\nEmbedding index built successfully.")
    print("Documents indexed:", total_documents)

    print("\nSaved files:")
    print("-", EMBEDDINGS_PATH)
    print("-", FAISS_INDEX_PATH)
    print("-", DOC_IDS_PATH)
    print("-", METADATA_PATH)


if __name__ == "__main__":
    main()
