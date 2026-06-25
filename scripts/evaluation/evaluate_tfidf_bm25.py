import sys
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService
from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "tfidf_bm25_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "tfidf_bm25_evaluation_per_query.csv"

TOP_K = 10

# للتجربة الأولى نستخدم 500 query حتى نتأكد أن كل شيء يعمل بسرعة.
# لاحقًا للتقرير النهائي اجعلها None لتقييم كل queries الموجودة في qrels.

MAX_QUERIES = None
##MAX_QUERIES = 1500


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

    query_ids = sorted(query_ids, key=lambda x: int(x) if x.isdigit() else x)

    if MAX_QUERIES is not None:
        query_ids = query_ids[:MAX_QUERIES]

    return query_ids, query_text_by_id, relevance_by_query


def get_tfidf_ranked_doc_ids(tfidf_service, query, top_k=10):
    processed_query = tfidf_service.preprocessor.preprocess(query)

    if not processed_query.strip():
        return []

    query_vector = tfidf_service.vectorizer.transform([processed_query])

    scores = (tfidf_service.tfidf_matrix @ query_vector.T).toarray().ravel()

    if np.max(scores) <= 0:
        return []

    top_k = min(top_k, len(scores))

    candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
    candidate_indices = candidate_indices[
        np.argsort(scores[candidate_indices])[::-1]
    ]

    ranked_doc_ids = []

    for index in candidate_indices:
        if scores[index] <= 0:
            continue

        ranked_doc_ids.append(tfidf_service.doc_ids[index])

    return ranked_doc_ids


def get_bm25_ranked_doc_ids(bm25_service, query, top_k=10):
    query_tokens = bm25_service.preprocessor.preprocess_tokens(query)

    if not query_tokens:
        return []

    scores = bm25_service.bm25.get_scores(query_tokens)

    if np.max(scores) <= 0:
        return []

    top_k = min(top_k, len(scores))

    candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
    candidate_indices = candidate_indices[
        np.argsort(scores[candidate_indices])[::-1]
    ]

    ranked_doc_ids = []

    for index in candidate_indices:
        if scores[index] <= 0:
            continue

        ranked_doc_ids.append(bm25_service.doc_ids[index])

    return ranked_doc_ids


def average_metric(rows, model_name, metric_name):
    values = [
        row[metric_name]
        for row in rows
        if row["model"] == model_name
    ]

    if not values:
        return 0.0

    return sum(values) / len(values)


def main():
    print("Loading evaluation queries and qrels...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)

    print("\nLoading TF-IDF service...")
    tfidf_service = TfidfSearchService()

    print("\nLoading BM25 service...")
    bm25_service = BM25SearchService()

    all_rows = []

    for counter, query_id in enumerate(query_ids, start=1):
        query_text = query_text_by_id[query_id]
        relevance_scores = relevance_by_query[query_id]

        tfidf_ranked_doc_ids = get_tfidf_ranked_doc_ids(
            tfidf_service,
            query_text,
            top_k=TOP_K
        )

        bm25_ranked_doc_ids = get_bm25_ranked_doc_ids(
            bm25_service,
            query_text,
            top_k=TOP_K
        )

        tfidf_metrics = EvaluationService.evaluate_query(
            ranked_doc_ids=tfidf_ranked_doc_ids,
            relevance_scores=relevance_scores,
            k=TOP_K
        )

        bm25_metrics = EvaluationService.evaluate_query(
            ranked_doc_ids=bm25_ranked_doc_ids,
            relevance_scores=relevance_scores,
            k=TOP_K
        )

        all_rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "model": "TF-IDF",
            "relevant_docs_count": len(relevance_scores),
            "retrieved_docs_count": len(tfidf_ranked_doc_ids),
            **tfidf_metrics
        })

        all_rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "model": "BM25",
            "relevant_docs_count": len(relevance_scores),
            "retrieved_docs_count": len(bm25_ranked_doc_ids),
            **bm25_metrics
        })

        if counter % 50 == 0:
            print(f"Evaluated queries: {counter}/{len(query_ids)}")

    metric_names = [
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        f"ap@{TOP_K}",
        f"mrr@{TOP_K}",
        f"ndcg@{TOP_K}"
    ]

    summary = {
        "title": "TF-IDF vs BM25 Offline Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "models": {}
    }

    for model_name in ["TF-IDF", "BM25"]:
        summary["models"][model_name] = {}

        for metric_name in metric_names:
            summary["models"][model_name][metric_name] = average_metric(
                rows=all_rows,
                model_name=model_name,
                metric_name=metric_name
            )

    summary["note"] = (
        "Evaluation is performed using qrels from the dataset. "
        "Precision@K and Recall@K measure relevance in the top K results. "
        "MAP@K and nDCG@K are used because ranked retrieval systems should be "
        "evaluated with ranking-aware metrics."
    )

    summary["created_at"] = datetime.now().isoformat(timespec="seconds")

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    with open(PER_QUERY_OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "query_id",
            "query_text",
            "model",
            "relevant_docs_count",
            "retrieved_docs_count",
            *metric_names
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nEvaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()