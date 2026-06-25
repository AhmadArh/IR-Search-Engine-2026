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

from services.retrieval_cache_service import RetrievalCacheService
from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "weighted_three_model_hybrid_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "weighted_three_model_hybrid_evaluation_per_query.csv"

EMBEDDING_DIR = Path("models/embeddings")
FAISS_INDEX_PATH = EMBEDDING_DIR / "faiss.index"
DOC_IDS_PATH = EMBEDDING_DIR / "embedding_doc_ids.joblib"
METADATA_PATH = EMBEDDING_DIR / "metadata.json"

TOP_K = 10

# بما أن retrieval_cache الحالي مبني على 500 query
MAX_QUERIES = None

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


def average_metric(rows, model_name, metric_name):
    values = [
        row[metric_name]
        for row in rows
        if row["model"] == model_name
    ]

    if not values:
        return 0.0

    return sum(values) / len(values)


def add_evaluation_row(
    all_rows,
    query_id,
    query_text,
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
        "query_text": query_text,
        "model": model_name,
        "relevant_docs_count": len(relevance_scores),
        "retrieved_docs_count": len(top_docs),
        **metrics
    })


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

        batch_query_texts = [
            query_text_by_id[query_id]
            for query_id in batch_query_ids
        ]

        query_embeddings = embedding_model.encode(
            batch_query_texts,
            batch_size=QUERY_BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        embedding_scores, embedding_indices = faiss_index.search(
            query_embeddings,
            CANDIDATE_POOL_SIZE
        )

        for batch_index, query_id in enumerate(batch_query_ids):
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
                    "Run build_retrieval_cache.py first."
                )

            if cached_bm25 is None:
                raise ValueError(
                    f"Missing BM25 cache for query_id={query_id}. "
                    "Run build_retrieval_cache.py first."
                )

            tfidf_ranked_doc_ids = cached_tfidf["ranked_doc_ids"][:CANDIDATE_POOL_SIZE]
            bm25_ranked_doc_ids = cached_bm25["ranked_doc_ids"][:CANDIDATE_POOL_SIZE]

            embedding_ranked_doc_ids = []

            for index_position in embedding_indices[batch_index]:
                if index_position == -1:
                    continue

                embedding_ranked_doc_ids.append(
                    embedding_doc_ids[index_position]
                )

            hybrid_two_model_doc_ids = reciprocal_rank_fusion(
                ranked_lists=[
                    tfidf_ranked_doc_ids,
                    bm25_ranked_doc_ids
                ],
                rrf_k=RRF_K,
                weights=[1.0, 1.0]
            )

            weighted_hybrid_three_model_doc_ids = reciprocal_rank_fusion(
                ranked_lists=[
                    tfidf_ranked_doc_ids,
                    bm25_ranked_doc_ids,
                    embedding_ranked_doc_ids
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
                query_text=query_text,
                model_name="TF-IDF",
                ranked_doc_ids=tfidf_ranked_doc_ids,
                relevance_scores=relevance_scores
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                query_text=query_text,
                model_name="BM25",
                ranked_doc_ids=bm25_ranked_doc_ids,
                relevance_scores=relevance_scores
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                query_text=query_text,
                model_name="Embedding-FAISS",
                ranked_doc_ids=embedding_ranked_doc_ids,
                relevance_scores=relevance_scores
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                query_text=query_text,
                model_name="Hybrid-RRF-2",
                ranked_doc_ids=hybrid_two_model_doc_ids,
                relevance_scores=relevance_scores
            )

            add_evaluation_row(
                all_rows=all_rows,
                query_id=query_id,
                query_text=query_text,
                model_name="Weighted-Hybrid-RRF-3",
                ranked_doc_ids=weighted_hybrid_three_model_doc_ids,
                relevance_scores=relevance_scores
            )

        print(f"Evaluated weighted three-model hybrid queries: {end}/{len(query_ids)}")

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
        "TF-IDF",
        "BM25",
        "Embedding-FAISS",
        "Hybrid-RRF-2",
        "Weighted-Hybrid-RRF-3"
    ]

    summary = {
        "title": "Weighted Three-Model Hybrid RRF Offline Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "cache_top_k": CACHE_TOP_K,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "rrf_k": RRF_K,
        "weights": {
            "tfidf_weight": TFIDF_WEIGHT,
            "bm25_weight": BM25_WEIGHT,
            "embedding_weight": EMBEDDING_WEIGHT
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
    summary["note"] = (
        "Weighted Three-model Hybrid-RRF combines cached TF-IDF ranked doc_ids, "
        "cached BM25 ranked doc_ids, and Embedding-FAISS ranked doc_ids using RRF. "
        f"Weights used: TF-IDF={TFIDF_WEIGHT}, BM25={BM25_WEIGHT}, Embedding={EMBEDDING_WEIGHT}. "
        "Evaluation compares retrieved doc_ids with qrels. "
        "Final online display still fetches raw_text from the documents table by doc_id."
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

    print("\nWeighted three-model hybrid evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()