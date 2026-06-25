
import sys
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.serial_hybrid_search_service import SerialHybridSearchService
from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "serial_hybrid_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "serial_hybrid_evaluation_per_query.csv"

TOP_K = 10

# نفس عدد queries المستخدم في باقي التقييمات للمقارنة العادلة.
MAX_QUERIES = 500

CANDIDATE_POOL_SIZE = 500
MAX_CANDIDATES_FOR_RERANK = 1000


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
        relevance_by_query[str(query_id)][str(doc_id)] = int(relevance)

    cursor.execute("""
    SELECT query_id, text
    FROM queries
    """)

    query_text_by_id = {
        str(query_id): text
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


def average_metric(rows, model_name, metric_name):
    values = [
        row[metric_name]
        for row in rows
        if row["model"] == model_name
    ]

    if not values:
        return 0.0

    return sum(values) / len(values)


def get_serial_ranked_doc_ids(service, query, candidate_source):
    candidates = service.build_candidate_set(
        query=query,
        candidate_source=candidate_source
    )

    reranked_results = service.rerank_candidates_with_embedding(
        query=query,
        candidates=candidates
    )

    ranked_doc_ids = [
        str(result["doc_id"])
        for result in reranked_results
    ]

    return ranked_doc_ids


def add_evaluation_row(
    all_rows,
    query_id,
    query_text,
    model_name,
    candidate_source,
    ranked_doc_ids,
    relevance_scores
):
    top_docs = ranked_doc_ids[:TOP_K]

    metrics = EvaluationService.evaluate_query(
        ranked_doc_ids=top_docs,
        relevance_scores=relevance_scores,
        k=TOP_K
    )

    all_rows.append({
        "query_id": query_id,
        "query_text": query_text,
        "model": model_name,
        "candidate_source": candidate_source,
        "relevant_docs_count": len(relevance_scores),
        "retrieved_docs_count": len(top_docs),
        **metrics
    })


def main():
    print("Loading qrels and queries...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)
    print("Candidate pool size:", CANDIDATE_POOL_SIZE)
    print("Max candidates for rerank:", MAX_CANDIDATES_FOR_RERANK)

    print("\nLoading Serial Hybrid Search Service...")
    service = SerialHybridSearchService(
        candidate_pool_size=CANDIDATE_POOL_SIZE,
        max_candidates_for_rerank=MAX_CANDIDATES_FOR_RERANK
    )

    serial_models = [
        {
            "model_name": "Serial-BM25-Embedding",
            "candidate_source": "bm25"
        },
        {
            "model_name": "Serial-TFIDF-Embedding",
            "candidate_source": "tfidf"
        },
        {
            "model_name": "Serial-Union-Embedding",
            "candidate_source": "union"
        }
    ]

    all_rows = []

    for counter, query_id in enumerate(query_ids, start=1):
        query_text = query_text_by_id[query_id]
        relevance_scores = relevance_by_query[query_id]

        for serial_model in serial_models:
            model_name = serial_model["model_name"]
            candidate_source = serial_model["candidate_source"]

            ranked_doc_ids = get_serial_ranked_doc_ids(
                service=service,
                query=query_text,
                candidate_source=candidate_source
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                query_text=query_text,
                model_name=model_name,
                candidate_source=candidate_source,
                ranked_doc_ids=ranked_doc_ids,
                relevance_scores=relevance_scores
            )

        if counter % 25 == 0:
            print(f"Evaluated serial hybrid queries: {counter}/{len(query_ids)}")

    per_query_metric_names = [
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        f"f1@{TOP_K}",
        f"ap@{TOP_K}",
        f"mrr@{TOP_K}",
        f"ndcg@{TOP_K}"
    ]

    summary_metric_names = {
        f"precision@{TOP_K}": f"precision@{TOP_K}",
        f"recall@{TOP_K}": f"recall@{TOP_K}",
        f"f1@{TOP_K}": f"f1@{TOP_K}",
        f"ap@{TOP_K}": f"map@{TOP_K}",
        f"mrr@{TOP_K}": f"mrr@{TOP_K}",
        f"ndcg@{TOP_K}": f"ndcg@{TOP_K}"
    }

    model_names = [
        "Serial-BM25-Embedding",
        "Serial-TFIDF-Embedding",
        "Serial-Union-Embedding"
    ]

    summary = {
        "title": "Serial Hybrid Retrieval Offline Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "max_candidates_for_rerank": MAX_CANDIDATES_FOR_RERANK,
        "serial_hybrid_strategy": (
            "First-stage lexical retrieval generates candidates, "
            "then Embedding similarity re-ranks only those candidates."
        ),
        "models": {}
    }

    for model_name in model_names:
        summary["models"][model_name] = {}

        for per_query_name, summary_name in summary_metric_names.items():
            summary["models"][model_name][summary_name] = average_metric(
                rows=all_rows,
                model_name=model_name,
                metric_name=per_query_name
            )

    best_model = max(
        model_names,
        key=lambda model_name: summary["models"][model_name][f"map@{TOP_K}"]
    )

    summary["best_model_by_map"] = best_model

    summary["note"] = (
        "This evaluation implements Serial Hybrid Retrieval. "
        "Unlike Parallel Hybrid RRF, where TF-IDF, BM25, and Embedding retrieve independently "
        "and results are fused, Serial Hybrid first generates a candidate set using a lexical model "
        "or a lexical union, then re-ranks those candidates using embedding cosine similarity. "
        "This satisfies the serial hybrid requirement and provides a comparison between "
        "BM25 candidates, TF-IDF candidates, and TF-IDF+BM25 union candidates."
    )

    summary["created_at"] = datetime.now().isoformat(timespec="seconds")

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    with open(PER_QUERY_OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "query_id",
            "query_text",
            "model",
            "candidate_source",
            "relevant_docs_count",
            "retrieved_docs_count",
            *per_query_metric_names
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nSerial hybrid evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()

