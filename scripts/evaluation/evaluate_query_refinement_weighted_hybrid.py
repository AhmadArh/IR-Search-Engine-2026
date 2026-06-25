
import sys
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import faiss
import joblib
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.query_refinement_service import QueryRefinementService
from services.retrieval_cache_service import RetrievalCacheService
from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService
from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "query_refinement_weighted_hybrid_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "query_refinement_weighted_hybrid_evaluation_per_query.csv"

EMBEDDING_DIR = Path("models/embeddings")
FAISS_INDEX_PATH = EMBEDDING_DIR / "faiss.index"
DOC_IDS_PATH = EMBEDDING_DIR / "embedding_doc_ids.joblib"
METADATA_PATH = EMBEDDING_DIR / "metadata.json"

TOP_K = 10

# نفس عدد queries المستخدم في باقي التقييمات للمقارنة العادلة.
MAX_QUERIES = 500

CACHE_TOP_K = 100
CANDIDATE_POOL_SIZE = 100
RRF_K = 60

TFIDF_WEIGHT = 0.5
BM25_WEIGHT = 0.7
EMBEDDING_WEIGHT = 2.0

QUERY_BATCH_SIZE = 64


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


def safe_query_text(*candidates):
    for candidate in candidates:
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()

    return ""


def get_tfidf_ranked_doc_ids(tfidf_service, query, top_k):
    processed_query = tfidf_service.preprocessor.preprocess(query)

    if not processed_query.strip():
        return []

    query_vector = tfidf_service.vectorizer.transform([processed_query])

    scores = (tfidf_service.tfidf_matrix @ query_vector.T).toarray().ravel()

    if scores.size == 0 or np.max(scores) <= 0:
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
    query_tokens = bm25_service.preprocessor.preprocess_tokens(query)

    if not query_tokens:
        return []

    scores = bm25_service.bm25.get_scores(query_tokens)

    if scores.size == 0 or np.max(scores) <= 0:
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


def search_embedding_batch(query_texts, embedding_model, faiss_index, embedding_doc_ids, top_k):
    query_embeddings = embedding_model.encode(
        query_texts,
        batch_size=QUERY_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = faiss_index.search(query_embeddings, top_k)

    batch_ranked_doc_ids = []

    for row_indices in indices:
        ranked_doc_ids = []

        for index_position in row_indices:
            if index_position == -1:
                continue

            ranked_doc_ids.append(
                embedding_doc_ids[index_position]
            )

        batch_ranked_doc_ids.append(ranked_doc_ids)

    return batch_ranked_doc_ids


def reciprocal_rank_fusion(ranked_lists, rrf_k=60, weights=None):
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


def add_evaluation_row(
    all_rows,
    query_id,
    original_query,
    normalized_query,
    corrected_query,
    spelling_corrections,
    refined_query,
    expanded_query,
    searched_query,
    model_name,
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
        "original_query": original_query,
        "normalized_query": normalized_query,
        "corrected_query": corrected_query,
        "spelling_corrections": json.dumps(spelling_corrections, ensure_ascii=False),
        "refined_query": refined_query,
        "expanded_query": expanded_query,
        "searched_query": searched_query,
        "model": model_name,
        "relevant_docs_count": len(relevance_scores),
        "retrieved_docs_count": len(top_docs),
        **metrics
    })


def average_metric(rows, model_name, metric_name):
    values = [
        row[metric_name]
        for row in rows
        if row["model"] == model_name
    ]

    if not values:
        return 0.0

    return sum(values) / len(values)


def get_cached_original_ranked_lists(cache_service, query_id):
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
            "Run build_retrieval_cache.py first."
        )

    if cached_bm25 is None:
        raise ValueError(
            f"Missing BM25 cache for query_id={query_id}. "
            "Run build_retrieval_cache.py first."
        )

    tfidf_ranked_doc_ids = cached_tfidf["ranked_doc_ids"][:CANDIDATE_POOL_SIZE]
    bm25_ranked_doc_ids = cached_bm25["ranked_doc_ids"][:CANDIDATE_POOL_SIZE]

    return tfidf_ranked_doc_ids, bm25_ranked_doc_ids


def main():
    print("Loading qrels and queries...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)
    print("Cache top K:", CACHE_TOP_K)
    print("Candidate pool size:", CANDIDATE_POOL_SIZE)
    print("RRF K:", RRF_K)
    print("Weights:")
    print("- TF-IDF:", TFIDF_WEIGHT)
    print("- BM25:", BM25_WEIGHT)
    print("- Embedding:", EMBEDDING_WEIGHT)

    print("\nLoading Query Refinement Service...")
    refinement_service = QueryRefinementService(
        use_wordnet=False,
        enable_spelling_correction=True
    )

    print("\nLoading Retrieval Cache Service...")
    cache_service = RetrievalCacheService(db_path=str(DB_PATH))

    print("\nCache counts:")
    print(cache_service.count_cached_results())

    print("\nLoading TF-IDF service for refined/expanded queries...")
    tfidf_service = TfidfSearchService()

    print("\nLoading BM25 service for refined/expanded queries...")
    bm25_service = BM25SearchService()

    print("\nLoading embedding metadata...")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        embedding_metadata = json.load(f)

    embedding_model_name = embedding_metadata["embedding_model"]

    print("Embedding model:", embedding_model_name)
    print("Embedding indexed documents:", embedding_metadata.get("documents_count"))

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(embedding_model_name)

    print("\nLoading FAISS index...")
    faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
    print("FAISS vectors:", faiss_index.ntotal)

    print("\nLoading embedding doc_ids...")
    embedding_doc_ids = joblib.load(DOC_IDS_PATH)
    print("Embedding doc_ids:", len(embedding_doc_ids))

    if faiss_index.ntotal != len(embedding_doc_ids):
        raise ValueError("FAISS vector count does not match embedding doc_ids count.")

    all_rows = []

    for start in range(0, len(query_ids), QUERY_BATCH_SIZE):
        end = min(start + QUERY_BATCH_SIZE, len(query_ids))

        batch_query_ids = query_ids[start:end]

        refinement_outputs = []

        original_queries = []
        refined_queries = []
        expanded_queries = []

        for query_id in batch_query_ids:
            original_query = query_text_by_id[query_id]
            refinement_output = refinement_service.refine(original_query)

            refined_query = safe_query_text(
                refinement_output["refined_query"],
                refinement_output["corrected_query"],
                refinement_output["normalized_query"],
                original_query
            )

            expanded_query = safe_query_text(
                refinement_output["expanded_query"],
                refined_query,
                original_query
            )

            refinement_outputs.append(refinement_output)

            original_queries.append(original_query)
            refined_queries.append(refined_query)
            expanded_queries.append(expanded_query)

        original_embedding_ranked_batches = search_embedding_batch(
            query_texts=original_queries,
            embedding_model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=CANDIDATE_POOL_SIZE
        )

        refined_embedding_ranked_batches = search_embedding_batch(
            query_texts=refined_queries,
            embedding_model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=CANDIDATE_POOL_SIZE
        )

        expanded_embedding_ranked_batches = search_embedding_batch(
            query_texts=expanded_queries,
            embedding_model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=CANDIDATE_POOL_SIZE
        )

        for batch_index, query_id in enumerate(batch_query_ids):
            relevance_scores = relevance_by_query[query_id]
            refinement_output = refinement_outputs[batch_index]

            original_query = refinement_output["original_query"]
            normalized_query = refinement_output["normalized_query"]
            corrected_query = refinement_output["corrected_query"]
            spelling_corrections = refinement_output["spelling_corrections"]

            refined_query = refined_queries[batch_index]
            expanded_query = expanded_queries[batch_index]

            original_tfidf_ranked_doc_ids, original_bm25_ranked_doc_ids = get_cached_original_ranked_lists(
                cache_service=cache_service,
                query_id=query_id
            )

            original_hybrid_doc_ids = reciprocal_rank_fusion(
                ranked_lists=[
                    original_tfidf_ranked_doc_ids,
                    original_bm25_ranked_doc_ids,
                    original_embedding_ranked_batches[batch_index]
                ],
                rrf_k=RRF_K,
                weights=[
                    TFIDF_WEIGHT,
                    BM25_WEIGHT,
                    EMBEDDING_WEIGHT
                ]
            )

            refined_tfidf_ranked_doc_ids = get_tfidf_ranked_doc_ids(
                tfidf_service=tfidf_service,
                query=refined_query,
                top_k=CANDIDATE_POOL_SIZE
            )

            refined_bm25_ranked_doc_ids = get_bm25_ranked_doc_ids(
                bm25_service=bm25_service,
                query=refined_query,
                top_k=CANDIDATE_POOL_SIZE
            )

            refined_hybrid_doc_ids = reciprocal_rank_fusion(
                ranked_lists=[
                    refined_tfidf_ranked_doc_ids,
                    refined_bm25_ranked_doc_ids,
                    refined_embedding_ranked_batches[batch_index]
                ],
                rrf_k=RRF_K,
                weights=[
                    TFIDF_WEIGHT,
                    BM25_WEIGHT,
                    EMBEDDING_WEIGHT
                ]
            )

            expanded_tfidf_ranked_doc_ids = get_tfidf_ranked_doc_ids(
                tfidf_service=tfidf_service,
                query=expanded_query,
                top_k=CANDIDATE_POOL_SIZE
            )

            expanded_bm25_ranked_doc_ids = get_bm25_ranked_doc_ids(
                bm25_service=bm25_service,
                query=expanded_query,
                top_k=CANDIDATE_POOL_SIZE
            )

            expanded_hybrid_doc_ids = reciprocal_rank_fusion(
                ranked_lists=[
                    expanded_tfidf_ranked_doc_ids,
                    expanded_bm25_ranked_doc_ids,
                    expanded_embedding_ranked_batches[batch_index]
                ],
                rrf_k=RRF_K,
                weights=[
                    TFIDF_WEIGHT,
                    BM25_WEIGHT,
                    EMBEDDING_WEIGHT
                ]
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                original_query=original_query,
                normalized_query=normalized_query,
                corrected_query=corrected_query,
                spelling_corrections=spelling_corrections,
                refined_query=refined_query,
                expanded_query=expanded_query,
                searched_query=original_query,
                model_name="Weighted-Hybrid-Original",
                ranked_doc_ids=original_hybrid_doc_ids,
                relevance_scores=relevance_scores
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                original_query=original_query,
                normalized_query=normalized_query,
                corrected_query=corrected_query,
                spelling_corrections=spelling_corrections,
                refined_query=refined_query,
                expanded_query=expanded_query,
                searched_query=refined_query,
                model_name="Weighted-Hybrid-Refined",
                ranked_doc_ids=refined_hybrid_doc_ids,
                relevance_scores=relevance_scores
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                original_query=original_query,
                normalized_query=normalized_query,
                corrected_query=corrected_query,
                spelling_corrections=spelling_corrections,
                refined_query=refined_query,
                expanded_query=expanded_query,
                searched_query=expanded_query,
                model_name="Weighted-Hybrid-Expanded",
                ranked_doc_ids=expanded_hybrid_doc_ids,
                relevance_scores=relevance_scores
            )

        print(f"Evaluated query refinement weighted hybrid queries: {end}/{len(query_ids)}")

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
        "Weighted-Hybrid-Original",
        "Weighted-Hybrid-Refined",
        "Weighted-Hybrid-Expanded"
    ]

    summary = {
        "title": "Query Refinement + Weighted Three-Model Hybrid RRF Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "cache_top_k_for_original_queries": CACHE_TOP_K,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "rrf_k": RRF_K,
        "weights": {
            "tfidf_weight": TFIDF_WEIGHT,
            "bm25_weight": BM25_WEIGHT,
            "embedding_weight": EMBEDDING_WEIGHT
        },
        "query_refinement": {
            "spelling_correction": True,
            "wordnet_expansion": False,
            "manual_expansion": True,
            "preprocessing": "v1_pos_aware_lemmatization"
        },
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

    original_map = summary["models"]["Weighted-Hybrid-Original"][f"map@{TOP_K}"]
    refined_map = summary["models"]["Weighted-Hybrid-Refined"][f"map@{TOP_K}"]
    expanded_map = summary["models"]["Weighted-Hybrid-Expanded"][f"map@{TOP_K}"]

    if refined_map >= original_map and refined_map >= expanded_map:
        best_variant = "Weighted-Hybrid-Refined"
    elif expanded_map >= original_map and expanded_map >= refined_map:
        best_variant = "Weighted-Hybrid-Expanded"
    else:
        best_variant = "Weighted-Hybrid-Original"

    summary["best_variant_by_map"] = best_variant

    summary["note"] = (
        "This evaluation compares the final weighted three-model Hybrid-RRF system "
        "before and after Query Refinement. "
        "Weighted-Hybrid-Original uses the original query. "
        "Weighted-Hybrid-Refined uses spelling correction and preprocessing. "
        "Weighted-Hybrid-Expanded uses refined tokens plus manual expansion terms. "
        "Original TF-IDF and BM25 ranked lists are read from retrieval_cache. "
        "Refined and expanded TF-IDF/BM25 ranked lists are computed directly because "
        "the existing cache was built only for original benchmark queries. "
        "Embedding results are computed using FAISS. "
        "On clean benchmark queries, refinement may not improve offline metrics, "
        "but it is useful for noisy real user queries with spelling mistakes."
    )

    summary["created_at"] = datetime.now().isoformat(timespec="seconds")

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    with open(PER_QUERY_OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "query_id",
            "original_query",
            "normalized_query",
            "corrected_query",
            "spelling_corrections",
            "refined_query",
            "expanded_query",
            "searched_query",
            "model",
            "relevant_docs_count",
            "retrieved_docs_count",
            *per_query_metric_names
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nQuery refinement weighted hybrid evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()

