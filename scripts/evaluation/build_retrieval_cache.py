import os
import sys
import sqlite3
from pathlib import Path

import numpy as np

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"



sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService
from services.retrieval_cache_service import RetrievalCacheService


DB_PATH = Path("data/ir_project.db")

# نبدأ بـ 500 للتجربة.
# بعد التأكد نغيّرها إلى None لبناء cache لكل 10000 query.
MAX_QUERIES = None

# نخزن top 100 من كل نموذج.
# هذا مفيد لاحقًا للـ Hybrid RRF.
CACHE_TOP_K = 100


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


def load_query_ids_and_texts():
    """
    هذه الدالة تجلب query_id و query_text من قاعدة البيانات.

    نحن لا نحتاج qrels هنا، لأننا لا نقيّم.
    نحن فقط نبني cache لنتائج البحث.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT query_id, text
    FROM queries
    """)

    rows = cursor.fetchall()
    conn.close()

    rows = sorted(
        rows,
        key=lambda row: int(row[0]) if str(row[0]).isdigit() else str(row[0])
    )

    if MAX_QUERIES is not None:
        rows = rows[:MAX_QUERIES]

    return rows


def get_tfidf_ranked_doc_ids_and_scores(tfidf_service, query, top_k):
    """
    هذه الدالة تحسب top_k documents باستخدام TF-IDF.

    المخرجات:
    - ranked_doc_ids
    - scores

    سنخزن الاثنين في cache.
    """
    processed_query = tfidf_service.preprocessor.preprocess(query)

    if not processed_query.strip():
        return [], []

    query_vector = tfidf_service.vectorizer.transform([processed_query])

    scores = (tfidf_service.tfidf_matrix @ query_vector.T).toarray().ravel()

    if np.max(scores) <= 0:
        return [], []

    top_k = min(top_k, len(scores))

    candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
    candidate_indices = candidate_indices[
        np.argsort(scores[candidate_indices])[::-1]
    ]

    ranked_doc_ids = []
    ranked_scores = []

    for index in candidate_indices:
        score = float(scores[index])

        if score <= 0:
            continue

        ranked_doc_ids.append(tfidf_service.doc_ids[index])
        ranked_scores.append(score)

    return ranked_doc_ids, ranked_scores


def get_bm25_ranked_doc_ids_and_scores(bm25_service, query, top_k):
    """
    هذه الدالة تحسب top_k documents باستخدام BM25.

    BM25 يرجع scores لكل الوثائق، ثم نأخذ أعلى top_k فقط.
    """
    query_tokens = bm25_service.preprocessor.preprocess_tokens(query)

    if not query_tokens:
        return [], []

    scores = bm25_service.bm25.get_scores(query_tokens)

    if np.max(scores) <= 0:
        return [], []

    top_k = min(top_k, len(scores))

    candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
    candidate_indices = candidate_indices[
        np.argsort(scores[candidate_indices])[::-1]
    ]

    ranked_doc_ids = []
    ranked_scores = []

    for index in candidate_indices:
        score = float(scores[index])

        if score <= 0:
            continue

        ranked_doc_ids.append(bm25_service.doc_ids[index])
        ranked_scores.append(score)

    return ranked_doc_ids, ranked_scores


def main():
    print("Loading queries...")
    query_rows = load_query_ids_and_texts()

    print("Queries to cache:", len(query_rows))
    print("Cache top K:", CACHE_TOP_K)

    print("\nLoading Retrieval Cache Service...")
    cache_service = RetrievalCacheService(db_path=str(DB_PATH))

    print("\nLoading TF-IDF service...")
    tfidf_service = TfidfSearchService()

    print("\nLoading BM25 service...")
    bm25_service = BM25SearchService()

    tfidf_computed = 0
    tfidf_skipped = 0

    bm25_computed = 0
    bm25_skipped = 0

    for counter, (query_id, query_text) in enumerate(query_rows, start=1):

        # -----------------------------
        # 1. TF-IDF Cache
        # -----------------------------
        cached_tfidf = cache_service.get_cached_result(
            query_id=query_id,
            model_name="TF-IDF",
            top_k=CACHE_TOP_K,
            parameters=TFIDF_PARAMETERS
        )

        if cached_tfidf is None:
            tfidf_doc_ids, tfidf_scores = get_tfidf_ranked_doc_ids_and_scores(
                tfidf_service=tfidf_service,
                query=query_text,
                top_k=CACHE_TOP_K
            )

            cache_service.save_result(
                query_id=query_id,
                model_name="TF-IDF",
                top_k=CACHE_TOP_K,
                parameters=TFIDF_PARAMETERS,
                ranked_doc_ids=tfidf_doc_ids,
                scores=tfidf_scores
            )

            tfidf_computed += 1
        else:
            tfidf_skipped += 1

        # -----------------------------
        # 2. BM25 Cache
        # -----------------------------
        cached_bm25 = cache_service.get_cached_result(
            query_id=query_id,
            model_name="BM25",
            top_k=CACHE_TOP_K,
            parameters=BM25_PARAMETERS
        )

        if cached_bm25 is None:
            bm25_doc_ids, bm25_scores = get_bm25_ranked_doc_ids_and_scores(
                bm25_service=bm25_service,
                query=query_text,
                top_k=CACHE_TOP_K
            )

            cache_service.save_result(
                query_id=query_id,
                model_name="BM25",
                top_k=CACHE_TOP_K,
                parameters=BM25_PARAMETERS,
                ranked_doc_ids=bm25_doc_ids,
                scores=bm25_scores
            )

            bm25_computed += 1
        else:
            bm25_skipped += 1

        if counter % 50 == 0:
            print(f"Processed queries: {counter}/{len(query_rows)}")
            print("Current cache counts:", cache_service.count_cached_results())

    print("\nRetrieval cache build completed.")

    print("\nTF-IDF computed:", tfidf_computed)
    print("TF-IDF skipped existing:", tfidf_skipped)

    print("\nBM25 computed:", bm25_computed)
    print("BM25 skipped existing:", bm25_skipped)

    print("\nFinal cache counts:")
    print(cache_service.count_cached_results())


if __name__ == "__main__":
    main()