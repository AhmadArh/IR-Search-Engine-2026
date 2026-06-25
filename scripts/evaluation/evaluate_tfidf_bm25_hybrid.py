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

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "tfidf_bm25_hybrid_rrf_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "tfidf_bm25_hybrid_rrf_evaluation_per_query.csv"

TOP_K = 10

# في البداية نستخدم 500 للتأكد أن الكود يعمل بسرعة.
# بعد نجاح التجربة يمكن تغييرها إلى None للتقييم الكامل.
MAX_QUERIES = 500

# عدد النتائج المرشحة من كل نموذج قبل الدمج
# نأخذ 100 من TF-IDF و 100 من BM25 ثم ندمجهم بـ RRF.
CANDIDATE_POOL_SIZE = 100

# قيمة RRF الشائعة. كلما زادت، يصبح الفرق بين الرتب أقل حدة.
RRF_K = 60


def load_queries_and_qrels():
    """
    هذه الدالة تقرأ queries و qrels من قاعدة البيانات.
    qrels تمثل الإجابات الصحيحة التي سنقارن نتائج البحث معها.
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

    query_ids = sorted(query_ids, key=lambda x: int(x) if x.isdigit() else x)

    if MAX_QUERIES is not None:
        query_ids = query_ids[:MAX_QUERIES]

    return query_ids, query_text_by_id, relevance_by_query


def get_tfidf_ranked_doc_ids(tfidf_service, query, top_k):
    """
    هذه الدالة تمثل Matching & Ranking لـ TF-IDF.
    تحول query إلى vector ثم تحسب التشابه مع documents.
    """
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


def get_bm25_ranked_doc_ids(bm25_service, query, top_k):
    """
    هذه الدالة تمثل Matching & Ranking لـ BM25.
    تحول query إلى tokens ثم تحسب BM25 score.
    """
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


def reciprocal_rank_fusion(ranked_lists, rrf_k=60, weights=None):
    """
    RRF يدمج القوائم حسب ترتيب الوثائق، وليس حسب raw scores.

    score(doc) = sum(weight / (rrf_k + rank))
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
    print("Loading evaluation queries and qrels...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)
    print("Candidate pool size:", CANDIDATE_POOL_SIZE)
    print("RRF K:", RRF_K)

    print("\nLoading TF-IDF service...")
    tfidf_service = TfidfSearchService()

    print("\nLoading BM25 service...")
    bm25_service = BM25SearchService()

    all_rows = []

    for counter, query_id in enumerate(query_ids, start=1):
        query_text = query_text_by_id[query_id]
        relevance_scores = relevance_by_query[query_id]

        # 1. ترتيب TF-IDF
        tfidf_ranked_doc_ids = get_tfidf_ranked_doc_ids(
            tfidf_service=tfidf_service,
            query=query_text,
            top_k=CANDIDATE_POOL_SIZE
        )

        # 2. ترتيب BM25
        bm25_ranked_doc_ids = get_bm25_ranked_doc_ids(
            bm25_service=bm25_service,
            query=query_text,
            top_k=CANDIDATE_POOL_SIZE
        )

        # 3. دمج الترتيبين باستخدام RRF
        hybrid_ranked_doc_ids = reciprocal_rank_fusion(
            ranked_lists=[
                tfidf_ranked_doc_ids,
                bm25_ranked_doc_ids
            ],
            rrf_k=RRF_K,
            weights=[1.0, 1.0]
        )

        # التقييم يحتاج top 10 فقط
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
            print(f"Evaluated queries: {counter}/{len(query_ids)}")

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
        "title": "TF-IDF vs BM25 vs Hybrid-RRF Offline Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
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
        "Hybrid-RRF combines TF-IDF and BM25 ranked lists using Reciprocal Rank Fusion. "
        "Raw TF-IDF and BM25 scores are not directly mixed. "
        "Evaluation is performed using qrels and ranking-aware metrics."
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

    print("\nHybrid evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()