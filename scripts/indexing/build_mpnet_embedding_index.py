from pathlib import Path
import argparse
import json
import sqlite3
import shutil
from datetime import datetime

import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "ir_project.db"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "embeddings_mpnet"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


def count_documents(max_docs=None):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents")
        total = cursor.fetchone()[0]

    if max_docs is not None:
        return min(total, max_docs)

    return total


def iter_documents(batch_size, max_docs=None):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()

        if max_docs is None:
            cursor.execute(
                """
                SELECT doc_id, raw_text
                FROM documents
                ORDER BY CAST(doc_id AS INTEGER)
                """
            )
        else:
            cursor.execute(
                """
                SELECT doc_id, raw_text
                FROM documents
                ORDER BY CAST(doc_id AS INTEGER)
                LIMIT ?
                """,
                (max_docs,)
            )

        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break

            doc_ids = [str(row[0]) for row in rows]
            texts = [row[1] if row[1] is not None else "" for row in rows]

            yield doc_ids, texts


def build_mpnet_index(
    output_dir,
    batch_size=128,
    index_batch_size=10000,
    max_docs=None,
    overwrite=False,
):
    output_dir = Path(output_dir)

    if output_dir.exists() and overwrite:
        print(f"Removing existing output directory: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings_path = output_dir / "document_embeddings.dat"
    faiss_index_path = output_dir / "faiss.index"
    doc_ids_path = output_dir / "embedding_doc_ids.joblib"
    metadata_path = output_dir / "metadata.json"

    if any(path.exists() for path in [embeddings_path, faiss_index_path, doc_ids_path, metadata_path]):
        raise RuntimeError(
            f"Output files already exist in {output_dir}. "
            "Use --overwrite if you want to rebuild."
        )

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    total_docs = count_documents(max_docs=max_docs)

    print("=" * 80)
    print("Building MPNet Embedding Index")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Database: {DB_PATH}")
    print(f"Output directory: {output_dir}")
    print(f"Model: {MODEL_NAME}")
    print(f"Documents to encode: {total_docs}")
    print(f"Batch size: {batch_size}")
    print("=" * 80)

    print("Loading MPNet model...")
    model = SentenceTransformer(MODEL_NAME)
    embedding_dim = model.get_sentence_embedding_dimension()

    print(f"Embedding dimension: {embedding_dim}")

    embeddings_memmap = np.memmap(
        embeddings_path,
        dtype="float32",
        mode="w+",
        shape=(total_docs, embedding_dim),
    )

    all_doc_ids = []
    current_index = 0

    progress = tqdm(total=total_docs, desc="Encoding documents", unit="docs")

    for doc_ids, texts in iter_documents(batch_size=batch_size, max_docs=max_docs):
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        batch_count = len(doc_ids)
        start = current_index
        end = current_index + batch_count

        embeddings_memmap[start:end] = embeddings
        all_doc_ids.extend(doc_ids)

        current_index = end
        progress.update(batch_count)

        if current_index % (batch_size * 20) == 0:
            embeddings_memmap.flush()

    progress.close()
    embeddings_memmap.flush()

    print("=" * 80)
    print("Finished encoding documents.")
    print(f"Encoded documents: {current_index}")
    print(f"Stored doc_ids: {len(all_doc_ids)}")

    if current_index != total_docs:
        raise RuntimeError(
            f"Encoded document count mismatch. Expected {total_docs}, got {current_index}"
        )

    print("=" * 80)
    print("Building FAISS IndexFlatIP index...")

    index = faiss.IndexFlatIP(embedding_dim)

    read_memmap = np.memmap(
        embeddings_path,
        dtype="float32",
        mode="r",
        shape=(total_docs, embedding_dim),
    )

    for start in tqdm(range(0, total_docs, index_batch_size), desc="Adding to FAISS", unit="batch"):
        end = min(start + index_batch_size, total_docs)
        batch_embeddings = np.asarray(read_memmap[start:end], dtype="float32")
        index.add(batch_embeddings)

    print(f"FAISS vectors: {index.ntotal}")

    if index.ntotal != total_docs:
        raise RuntimeError(
            f"FAISS index count mismatch. Expected {total_docs}, got {index.ntotal}"
        )

    print("Saving FAISS index...")
    faiss.write_index(index, str(faiss_index_path))

    print("Saving doc IDs...")
    joblib.dump(all_doc_ids, doc_ids_path)

    metadata = {
        "model_name": MODEL_NAME,
        "embedding_type": "MPNet",
        "embedding_dimension": embedding_dim,
        "documents_count": total_docs,
        "faiss_index_type": "IndexFlatIP",
        "similarity": "cosine_similarity_via_normalized_inner_product",
        "source_database": str(DB_PATH),
        "source_table": "documents",
        "source_column": "raw_text",
        "embeddings_file": str(embeddings_path),
        "faiss_index_file": str(faiss_index_path),
        "doc_ids_file": str(doc_ids_path),
        "created_at": datetime.now().isoformat(),
        "batch_size": batch_size,
        "index_batch_size": index_batch_size,
        "max_docs": max_docs,
    }

    print("Saving metadata...")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("=" * 80)
    print("MPNet Embedding Index built successfully.")
    print(f"Embeddings: {embeddings_path}")
    print(f"FAISS index: {faiss_index_path}")
    print(f"Doc IDs: {doc_ids_path}")
    print(f"Metadata: {metadata_path}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Build full MPNet FAISS embedding index for the IR project."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for MPNet embedding index files.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Encoding batch size. Use 64 if memory is low.",
    )

    parser.add_argument(
        "--index-batch-size",
        type=int,
        default=10000,
        help="Batch size for adding embeddings to FAISS.",
    )

    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional limit for testing. Do not use for final full index.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing MPNet output directory.",
    )

    args = parser.parse_args()

    build_mpnet_index(
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        index_batch_size=args.index_batch_size,
        max_docs=args.max_docs,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()