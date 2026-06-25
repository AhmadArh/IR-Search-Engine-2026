import sys
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.retrieval_cache_service import RetrievalCacheService
from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "cached_tfidf_bm25_hybrid_rrf_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "cached_tfidf_bm25_hybrid_rrf_evaluation_per_query.csv"

TOP_K = 10

# يجب أن تكون نفس عدد queries التي خزناها في cache.
MAX_QUERIES = 500

# يجب أن تكون نفس قيمة CACHE_TOP_K في build_retrieval_cache.py
CACHE_TOP_K = 100

# عدد المرشحين الذي سنستخدمه من cache قبل RRF.
CANDIDATE_POOL_SIZE = 100

RRF_K = 60


TFIDF_PARAMETERS = {
    "model": "TF-IDF",
    "index_file": "models/tfidf_matrix.npz",
    "vectorizer_file": "models/tfidf_vectorizer.joblib",
    "doc_ids_file": "models/tfidf_doc_ids.joblib",
    "preprocessing_version": "v1_pos_aware_lemmatization"
}


BM25_PARAMETERS = {
    "model": "BM25",
    "index_file": "models/bm25/index.joblib",
    "doc_ids_file": "models/bm25/doc_ids.joblib",
    "k1": 1.5,
    "b": 0.75,
    "preprocessing_version": "v1_pos_aware_lemmatization"
}


def load_queries_and_qrels():
    """
    نقرأ queries التي لديها qrels.

    qrels هي ground truth:
    أي الوثائق الصحيحة لكل query.
    """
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


def reciprocal_rank_fusion(ranked_lists, rrf_k=60, weights=None):
    """
    دمج النتائج باستخدام RRF.

    لا نستخدم raw scores لأن TF-IDF و BM25 درجاتهما ليست على نفس المقياس.
    نستخدم فقط ترتيب الوثائق.
    """
    if weights is None:
        weights = [1.0 for _ in ranked_lists]

    scores = defaultdict(float)

    for list_index, ranked_doc_ids in enumerate(ranked_lists):
        weight = weights[list_index]

        for rank, doc_id in enumerate(ranked_doc_ids, start=1):
            scores[doc_id] += weight / (rrf_k + rank)

    fused_doc_ids = sorted(
        scores.keys(),
        key=lambda doc_id: (-scores[doc_id], doc_id)
    )

    return fused_doc_ids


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
    print("Loading qrels and queries...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)
    print("Cache top K:", CACHE_TOP_K)
    print("Candidate pool size:", CANDIDATE_POOL_SIZE)
    print("RRF K:", RRF_K)

    print("\nLoading Retrieval Cache Service...")
    cache_service = RetrievalCacheService(db_path=str(DB_PATH))

    print("\nCache counts:")
    print(cache_service.count_cached_results())

    all_rows = []

    for counter, query_id in enumerate(query_ids, start=1):
        query_text = query_text_by_id[query_id]
        relevance_scores = relevance_by_query[query_id]

        cached_tfidf = cache_service.get_cached_result(
            query_id=query_id,
            model_name="TF-IDF",
            top_k=CACHE_TOP_K,
            parameters=TFIDF_PARAMETERS
        )

        cached_bm25 = cache_service.get_cached_result(
            query_id=query_id,
            model_name="BM25",
            top_k=CACHE_TOP_K,
            parameters=BM25_PARAMETERS
        )

        if cached_tfidf is None:
            raise ValueError(
                f"Missing TF-IDF cache for query_id={query_id}. "
                f"Run build_retrieval_cache.py first with CACHE_TOP_K={CACHE_TOP_K}."
            )

        if cached_bm25 is None:
            raise ValueError(
                f"Missing BM25 cache for query_id={query_id}. "
                f"Run build_retrieval_cache.py first with CACHE_TOP_K={CACHE_TOP_K}."
            )

        tfidf_ranked_doc_ids = cached_tfidf["ranked_doc_ids"][:CANDIDATE_POOL_SIZE]
        bm25_ranked_doc_ids = cached_bm25["ranked_doc_ids"][:CANDIDATE_POOL_SIZE]

        hybrid_ranked_doc_ids = reciprocal_rank_fusion(
            ranked_lists=[
                tfidf_ranked_doc_ids,
                bm25_ranked_doc_ids
            ],
            rrf_k=RRF_K,
            weights=[1.0, 1.0]
        )

        tfidf_top_k = tfidf_ranked_doc_ids[:TOP_K]
        bm25_top_k = bm25_ranked_doc_ids[:TOP_K]
        hybrid_top_k = hybrid_ranked_doc_ids[:TOP_K]

        tfidf_metrics = EvaluationService.evaluate_query(
            ranked_doc_ids=tfidf_top_k,
            relevance_scores=relevance_scores,
            k=TOP_K
        )

        bm25_metrics = EvaluationService.evaluate_query(
            ranked_doc_ids=bm25_top_k,
            relevance_scores=relevance_scores,
            k=TOP_K
        )

        hybrid_metrics = EvaluationService.evaluate_query(
            ranked_doc_ids=hybrid_top_k,
            relevance_scores=relevance_scores,
            k=TOP_K
        )

        all_rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "model": "TF-IDF",
            "relevant_docs_count": len(relevance_scores),
            "retrieved_docs_count": len(tfidf_top_k),
            **tfidf_metrics
        })

        all_rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "model": "BM25",
            "relevant_docs_count": len(relevance_scores),
            "retrieved_docs_count": len(bm25_top_k),
            **bm25_metrics
        })

        all_rows.append({
            "query_id": query_id,
            "query_text": query_text,
            "model": "Hybrid-RRF",
            "relevant_docs_count": len(relevance_scores),
            "retrieved_docs_count": len(hybrid_top_k),
            **hybrid_metrics
        })

        if counter % 50 == 0:
            print(f"Evaluated from cache: {counter}/{len(query_ids)}")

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

    summary = {
        "title": "Cached TF-IDF vs BM25 vs Hybrid-RRF Offline Evaluation",
        "evaluation_type": "Offline Evaluation using Retrieval Cache",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "cache_top_k": CACHE_TOP_K,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "rrf_k": RRF_K,
        "models": {}
    }

    for model_name in ["TF-IDF", "BM25", "Hybrid-RRF"]:
        summary["models"][model_name] = {}

        for per_query_name, summary_name in summary_metric_names.items():
            summary["models"][model_name][summary_name] = average_metric(
                rows=all_rows,
                model_name=model_name,
                metric_name=per_query_name
            )

    summary["note"] = (
        "This evaluation reads precomputed TF-IDF and BM25 ranked results "
        "from retrieval_cache instead of recomputing retrieval scores. "
        "Hybrid-RRF is computed from cached ranked doc_ids using Reciprocal Rank Fusion."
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
            *per_query_metric_names
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nCached evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()