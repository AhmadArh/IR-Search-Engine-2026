
import sys
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import faiss
import joblib
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

EMBEDDING_DIR = Path("models/embeddings")
FAISS_INDEX_PATH = EMBEDDING_DIR / "faiss.index"
DOC_IDS_PATH = EMBEDDING_DIR / "embedding_doc_ids.joblib"
METADATA_PATH = EMBEDDING_DIR / "metadata.json"

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "embedding_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "embedding_evaluation_per_query.csv"

TOP_K = 10

# نبدأ بـ 500 مثل تقييم Hybrid السابق.
# بعد نجاح التجربة يمكن تغييرها إلى None للتقييم الكامل.
MAX_QUERIES = 500

QUERY_BATCH_SIZE = 64


def load_queries_and_qrels():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT query_id, doc_id, relevance
    FROM qrels
    WHERE relevance > 0
    """)

    qrels_rows = cursor.fetchall()

    relevance_by_query = defaultdict(dict)

    for query_id, doc_id, relevance in qrels_rows:
        relevance_by_query[query_id][doc_id] = int(relevance)

    cursor.execute("""
    SELECT query_id, text
    FROM queries
    """)

    query_text_by_id = {
        query_id: text
        for query_id, text in cursor.fetchall()
    }

    conn.close()

    query_ids = [
        query_id
        for query_id in relevance_by_query.keys()
        if query_id in query_text_by_id
    ]

    query_ids = sorted(
        query_ids,
        key=lambda x: int(x) if str(x).isdigit() else str(x)
    )

    if MAX_QUERIES is not None:
        query_ids = query_ids[:MAX_QUERIES]

    return query_ids, query_text_by_id, relevance_by_query


def average_metric(rows, metric_name):
    values = [
        row[metric_name]
        for row in rows
        if metric_name in row
    ]

    if not values:
        return 0.0

    return sum(values) / len(values)


def main():
    print("Loading qrels and queries...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)
    print("Query batch size:", QUERY_BATCH_SIZE)

    print("\nLoading embedding metadata...")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model_name = metadata["embedding_model"]

    print("Embedding model:", model_name)
    print("Indexed documents count:", metadata.get("documents_count"))

    print("\nLoading embedding model...")
    model = SentenceTransformer(model_name)

    print("\nLoading FAISS index...")
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    print("FAISS vectors:", index.ntotal)

    print("\nLoading embedding doc_ids...")
    doc_ids = joblib.load(DOC_IDS_PATH)

    print("doc_ids:", len(doc_ids))

    if index.ntotal != len(doc_ids):
        raise ValueError(
            f"FAISS vectors count {index.ntotal} does not match doc_ids count {len(doc_ids)}"
        )

    all_rows = []

    for start in range(0, len(query_ids), QUERY_BATCH_SIZE):
        end = min(start + QUERY_BATCH_SIZE, len(query_ids))

        batch_query_ids = query_ids[start:end]

        batch_query_texts = [
            query_text_by_id[query_id]
            for query_id in batch_query_ids
        ]

        query_embeddings = model.encode(
            batch_query_texts,
            batch_size=QUERY_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = index.search(query_embeddings, TOP_K)

        for batch_index, query_id in enumerate(batch_query_ids):
            query_text = query_text_by_id[query_id]
            relevance_scores = relevance_by_query[query_id]

            ranked_doc_ids = []

            for index_position in indices[batch_index]:
                if index_position == -1:
                    continue

                ranked_doc_ids.append(doc_ids[index_position])

            metrics = EvaluationService.evaluate_query(
                ranked_doc_ids=ranked_doc_ids,
                relevance_scores=relevance_scores,
                k=TOP_K
            )

            all_rows.append({
                "query_id": query_id,
                "query_text": query_text,
                "model": "Embedding-FAISS",
                "relevant_docs_count": len(relevance_scores),
                "retrieved_docs_count": len(ranked_doc_ids),
                **metrics
            })

        print(f"Evaluated embedding queries: {end}/{len(query_ids)}")

    summary = {
        "title": "Embedding FAISS Offline Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "model": "Embedding-FAISS",
        "embedding_model": model_name,
        "faiss_vectors": index.ntotal,
        "documents_count": len(doc_ids),
        "metrics": {
            f"precision@{TOP_K}": average_metric(all_rows, f"precision@{TOP_K}"),
            f"recall@{TOP_K}": average_metric(all_rows, f"recall@{TOP_K}"),
            f"f1@{TOP_K}": average_metric(all_rows, f"f1@{TOP_K}"),
            f"map@{TOP_K}": average_metric(all_rows, f"ap@{TOP_K}"),
            f"mrr@{TOP_K}": average_metric(all_rows, f"mrr@{TOP_K}"),
            f"ndcg@{TOP_K}": average_metric(all_rows, f"ndcg@{TOP_K}")
        },
        "note": (
            "Embedding evaluation uses FAISS to retrieve top doc_ids from the full embedding index. "
            "Evaluation compares retrieved doc_ids with qrels. "
            "Final online display still fetches original raw_text from the documents table by doc_id."
        ),
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    per_query_metric_names = [
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        f"f1@{TOP_K}",
        f"ap@{TOP_K}",
        f"mrr@{TOP_K}",
        f"ndcg@{TOP_K}"
    ]

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    with open(PER_QUERY_OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "query_id",
            "query_text",
            "model",
            "relevant_docs_count",
            "retrieved_docs_count",
            *per_query_metric_names
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nEmbedding evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()

