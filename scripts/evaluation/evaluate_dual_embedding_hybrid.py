from pathlib import Path
import sys
import json
import csv
import math
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Set, Tuple

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from services.dual_embedding_hybrid_search_service import DualEmbeddingHybridSearchService


DB_PATH = PROJECT_ROOT / "data" / "ir_project.db"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "evaluation"

TOP_K = 10
CANDIDATE_POOL_SIZE = 100
RRF_K = 60
MAX_QUERIES = 10000

MINILM_WEIGHT = 1.0
MPNET_WEIGHT = 1.0


def load_evaluation_queries(
    db_path: Path,
    max_queries: int = 500,
) -> Tuple[List[Tuple[str, str]], Dict[str, Set[str]]]:
    """
    Load queries that have qrels from SQLite.

    Returns:
    - queries: [(query_id, query_text), ...]
    - qrels: {query_id: {relevant_doc_id, ...}}
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT q.query_id, q.text
            FROM queries q
            INNER JOIN (
                SELECT DISTINCT query_id
                FROM qrels
                WHERE relevance > 0
            ) qr ON q.query_id = qr.query_id
            ORDER BY CAST(q.query_id AS INTEGER)
            LIMIT ?
            """,
            (max_queries,),
        )
        queries = [(str(qid), text) for qid, text in cursor.fetchall()]

        query_ids = [qid for qid, _ in queries]

        if not query_ids:
            return [], {}

        placeholders = ",".join(["?"] * len(query_ids))

        cursor.execute(
            f"""
            SELECT query_id, doc_id
            FROM qrels
            WHERE relevance > 0
              AND query_id IN ({placeholders})
            """,
            tuple(query_ids),
        )

        qrels: Dict[str, Set[str]] = {}

        for query_id, doc_id in cursor.fetchall():
            query_id = str(query_id)
            doc_id = str(doc_id)

            if query_id not in qrels:
                qrels[query_id] = set()

            qrels[query_id].add(doc_id)

    return queries, qrels


def normalize_ranked_doc_ids(
    service: DualEmbeddingHybridSearchService,
    results: Any,
    limit: int,
) -> List[str]:
    """
    Convert service outputs to ranked doc_id list.
    Handles dict/list/string formats robustly.
    """
    normalized_items = service._normalize_service_results(results)

    doc_ids: List[str] = []

    for item in normalized_items:
        doc_id = service._extract_doc_id(item)

        if doc_id is None:
            continue

        doc_ids.append(str(doc_id))

        if len(doc_ids) >= limit:
            break

    return doc_ids


def reciprocal_rank_fusion(
    service: DualEmbeddingHybridSearchService,
    minilm_results: Any,
    mpnet_results: Any,
    top_k: int = 10,
    rrf_k: int = 60,
    minilm_weight: float = 1.0,
    mpnet_weight: float = 1.0,
) -> List[str]:
    """
    Fuse MiniLM and MPNet ranked lists using weighted RRF.
    """
    minilm_items = service._normalize_service_results(minilm_results)
    mpnet_items = service._normalize_service_results(mpnet_results)

    fused: Dict[str, float] = {}

    for rank, item in enumerate(minilm_items, start=1):
        doc_id = service._extract_doc_id(item)
        if not doc_id:
            continue

        if doc_id not in fused:
            fused[doc_id] = 0.0

        fused[doc_id] += minilm_weight * (1.0 / (rrf_k + rank))

    for rank, item in enumerate(mpnet_items, start=1):
        doc_id = service._extract_doc_id(item)
        if not doc_id:
            continue

        if doc_id not in fused:
            fused[doc_id] = 0.0

        fused[doc_id] += mpnet_weight * (1.0 / (rrf_k + rank))

    ranked_doc_ids = [
        doc_id
        for doc_id, _ in sorted(
            fused.items(),
            key=lambda pair: pair[1],
            reverse=True,
        )
    ]

    return ranked_doc_ids[:top_k]


def precision_at_k(ranked_doc_ids: List[str], relevant_doc_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0

    retrieved = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in retrieved if doc_id in relevant_doc_ids)

    return hits / k


def recall_at_k(ranked_doc_ids: List[str], relevant_doc_ids: Set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0

    retrieved = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in retrieved if doc_id in relevant_doc_ids)

    return hits / len(relevant_doc_ids)


def f1_at_k(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0

    return (2 * precision * recall) / (precision + recall)


def average_precision_at_k(
    ranked_doc_ids: List[str],
    relevant_doc_ids: Set[str],
    k: int,
) -> float:
    if not relevant_doc_ids:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            hits += 1
            precision_sum += hits / rank

    denominator = min(len(relevant_doc_ids), k)

    if denominator == 0:
        return 0.0

    return precision_sum / denominator


def reciprocal_rank_at_k(
    ranked_doc_ids: List[str],
    relevant_doc_ids: Set[str],
    k: int,
) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    ranked_doc_ids: List[str],
    relevant_doc_ids: Set[str],
    k: int,
) -> float:
    dcg = 0.0

    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        relevance = 1.0 if doc_id in relevant_doc_ids else 0.0

        if relevance > 0:
            dcg += relevance / math.log2(rank + 1)

    ideal_hits = min(len(relevant_doc_ids), k)

    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    if idcg == 0:
        return 0.0

    return dcg / idcg


def evaluate_ranked_list(
    ranked_doc_ids: List[str],
    relevant_doc_ids: Set[str],
    k: int = 10,
) -> Dict[str, float]:
    precision = precision_at_k(ranked_doc_ids, relevant_doc_ids, k)
    recall = recall_at_k(ranked_doc_ids, relevant_doc_ids, k)

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"f1@{k}": f1_at_k(precision, recall),
        f"ap@{k}": average_precision_at_k(ranked_doc_ids, relevant_doc_ids, k),
        f"mrr@{k}": reciprocal_rank_at_k(ranked_doc_ids, relevant_doc_ids, k),
        f"ndcg@{k}": ndcg_at_k(ranked_doc_ids, relevant_doc_ids, k),
    }


def mean_metric(per_query_rows: List[Dict[str, Any]], model_name: str, metric_name: str) -> float:
    values = [
        row[metric_name]
        for row in per_query_rows
        if row["model"] == model_name
    ]

    if not values:
        return 0.0

    return sum(values) / len(values)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("Evaluating Dual-Embedding Hybrid Search")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Database: {DB_PATH}")
    print(f"Top K: {TOP_K}")
    print(f"Candidate pool size: {CANDIDATE_POOL_SIZE}")
    print(f"RRF k: {RRF_K}")
    print(f"Max queries: {MAX_QUERIES}")
    print("=" * 100)

    queries, qrels = load_evaluation_queries(
        db_path=DB_PATH,
        max_queries=MAX_QUERIES,
    )

    print(f"Loaded evaluation queries: {len(queries)}")

    if not queries:
        raise RuntimeError("No evaluation queries found. Check queries/qrels tables.")

    service = DualEmbeddingHybridSearchService()

    per_query_rows: List[Dict[str, Any]] = []

    model_names = [
        "MiniLM-FAISS",
        "MPNet-FAISS",
        "Dual-Embedding-Hybrid-RRF",
    ]

    for query_id, query_text in tqdm(queries, desc="Evaluating queries"):
        relevant_doc_ids = qrels.get(query_id, set())

        minilm_results = service._run_minilm_search(
            query=query_text,
            top_k=CANDIDATE_POOL_SIZE,
        )

        mpnet_results = service._run_mpnet_search(
            query=query_text,
            top_k=CANDIDATE_POOL_SIZE,
        )

        minilm_doc_ids = normalize_ranked_doc_ids(
            service=service,
            results=minilm_results,
            limit=TOP_K,
        )

        mpnet_doc_ids = normalize_ranked_doc_ids(
            service=service,
            results=mpnet_results,
            limit=TOP_K,
        )

        dual_doc_ids = reciprocal_rank_fusion(
            service=service,
            minilm_results=minilm_results,
            mpnet_results=mpnet_results,
            top_k=TOP_K,
            rrf_k=RRF_K,
            minilm_weight=MINILM_WEIGHT,
            mpnet_weight=MPNET_WEIGHT,
        )

        model_to_doc_ids = {
            "MiniLM-FAISS": minilm_doc_ids,
            "MPNet-FAISS": mpnet_doc_ids,
            "Dual-Embedding-Hybrid-RRF": dual_doc_ids,
        }

        for model_name, ranked_doc_ids in model_to_doc_ids.items():
            metrics = evaluate_ranked_list(
                ranked_doc_ids=ranked_doc_ids,
                relevant_doc_ids=relevant_doc_ids,
                k=TOP_K,
            )

            row = {
                "query_id": query_id,
                "query_text": query_text,
                "model": model_name,
                "relevant_count": len(relevant_doc_ids),
                "retrieved_doc_ids": " ".join(ranked_doc_ids),
                **metrics,
            }

            per_query_rows.append(row)

    metric_names = [
        f"precision@{TOP_K}",
        f"recall@{TOP_K}",
        f"f1@{TOP_K}",
        f"ap@{TOP_K}",
        f"mrr@{TOP_K}",
        f"ndcg@{TOP_K}",
    ]

    summary = {
        "evaluation_name": "dual_embedding_hybrid_evaluation",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "beir/quora/test",
        "evaluated_queries_count": len(queries),
        "top_k": TOP_K,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "rrf_k": RRF_K,
        "weights": {
            "MiniLM": MINILM_WEIGHT,
            "MPNet": MPNET_WEIGHT,
        },
        "models": {},
    }

    for model_name in model_names:
        summary["models"][model_name] = {
            metric_name: mean_metric(
                per_query_rows=per_query_rows,
                model_name=model_name,
                metric_name=metric_name,
            )
            for metric_name in metric_names
        }

    summary_path = OUTPUT_DIR / "dual_embedding_hybrid_evaluation_summary.json"
    per_query_path = OUTPUT_DIR / "dual_embedding_hybrid_evaluation_per_query.csv"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    with open(per_query_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query_id",
                "query_text",
                "model",
                "relevant_count",
                "retrieved_doc_ids",
                *metric_names,
            ],
        )
        writer.writeheader()
        writer.writerows(per_query_rows)

    print("=" * 100)
    print("Dual-Embedding Hybrid evaluation completed successfully.")
    print(f"Summary: {summary_path}")
    print(f"Per-query CSV: {per_query_path}")
    print("=" * 100)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
