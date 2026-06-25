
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

from services.query_refinement_service import QueryRefinementService
from services.evaluation_service import EvaluationService


DB_PATH = Path("data/ir_project.db")

REPORTS_DIR = Path("reports/evaluation")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = REPORTS_DIR / "query_refinement_embedding_evaluation_summary.json"
PER_QUERY_OUTPUT_PATH = REPORTS_DIR / "query_refinement_embedding_evaluation_per_query.csv"

EMBEDDING_DIR = Path("models/embeddings")
FAISS_INDEX_PATH = EMBEDDING_DIR / "faiss.index"
DOC_IDS_PATH = EMBEDDING_DIR / "embedding_doc_ids.joblib"
METADATA_PATH = EMBEDDING_DIR / "metadata.json"

TOP_K = 10

# نبدأ بـ 500 مثل باقي evaluations للمقارنة العادلة.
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


def safe_query_text(*candidates):
    for candidate in candidates:
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()

    return ""


def search_batch(query_texts, embedding_model, faiss_index, embedding_doc_ids, top_k):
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


def main():
    print("Loading qrels and queries...")
    query_ids, query_text_by_id, relevance_by_query = load_queries_and_qrels()

    print("Evaluation queries:", len(query_ids))
    print("Top K:", TOP_K)
    print("Query batch size:", QUERY_BATCH_SIZE)

    print("\nLoading Query Refinement Service...")
    refinement_service = QueryRefinementService(
        use_wordnet=False,
        enable_spelling_correction=True
    )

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

        original_ranked_batches = search_batch(
            query_texts=original_queries,
            embedding_model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=TOP_K
        )

        refined_ranked_batches = search_batch(
            query_texts=refined_queries,
            embedding_model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=TOP_K
        )

        expanded_ranked_batches = search_batch(
            query_texts=expanded_queries,
            embedding_model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=TOP_K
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
                model_name="Embedding-Original",
                ranked_doc_ids=original_ranked_batches[batch_index],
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
                model_name="Embedding-Refined",
                ranked_doc_ids=refined_ranked_batches[batch_index],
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
                model_name="Embedding-Expanded",
                ranked_doc_ids=expanded_ranked_batches[batch_index],
                relevance_scores=relevance_scores
            )

        print(f"Evaluated query refinement embedding queries: {end}/{len(query_ids)}")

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
        "Embedding-Original",
        "Embedding-Refined",
        "Embedding-Expanded"
    ]

    summary = {
        "title": "Query Refinement + Embedding-FAISS Offline Evaluation",
        "evaluation_type": "Offline Evaluation",
        "top_k": TOP_K,
        "max_queries": MAX_QUERIES,
        "evaluated_queries_count": len(query_ids),
        "embedding_model": embedding_model_name,
        "faiss_vectors": faiss_index.ntotal,
        "documents_count": len(embedding_doc_ids),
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

    original_map = summary["models"]["Embedding-Original"][f"map@{TOP_K}"]
    refined_map = summary["models"]["Embedding-Refined"][f"map@{TOP_K}"]
    expanded_map = summary["models"]["Embedding-Expanded"][f"map@{TOP_K}"]

    if refined_map >= original_map and refined_map >= expanded_map:
        best_variant = "Embedding-Refined"
    elif expanded_map >= original_map and expanded_map >= refined_map:
        best_variant = "Embedding-Expanded"
    else:
        best_variant = "Embedding-Original"

    summary["best_variant_by_map"] = best_variant

    summary["note"] = (
        "This evaluation compares Embedding-FAISS search before and after Query Refinement. "
        "Embedding-Original uses the raw query text. "
        "Embedding-Refined uses spelling correction and preprocessing. "
        "Embedding-Expanded uses refined tokens plus manual expansion terms. "
        "Evaluation compares retrieved doc_ids with qrels. "
        "On clean benchmark queries, refinement may not always improve all metrics, "
        "but it is valuable for noisy real user queries with spelling mistakes."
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

    print("\nQuery refinement embedding evaluation completed successfully.")

    print("\nSummary:")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", PER_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()

