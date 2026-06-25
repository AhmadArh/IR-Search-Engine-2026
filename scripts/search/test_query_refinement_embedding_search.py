
import sys
import json
import sqlite3
from pathlib import Path

import faiss
import joblib
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.query_refinement_service import QueryRefinementService


DB_PATH = Path("data/ir_project.db")

EMBEDDING_DIR = Path("models/embeddings")
FAISS_INDEX_PATH = EMBEDDING_DIR / "faiss.index"
DOC_IDS_PATH = EMBEDDING_DIR / "embedding_doc_ids.joblib"
METADATA_PATH = EMBEDDING_DIR / "metadata.json"

TOP_K = 5


def fetch_raw_texts(doc_ids):
    if not doc_ids:
        return {}

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    placeholders = ",".join(["?"] * len(doc_ids))

    cursor.execute(
        f"""
        SELECT doc_id, raw_text
        FROM documents
        WHERE doc_id IN ({placeholders})
        """,
        [str(doc_id) for doc_id in doc_ids]
    )

    rows = cursor.fetchall()
    conn.close()

    return {
        str(doc_id): raw_text
        for doc_id, raw_text in rows
    }


def embedding_search(query, model, faiss_index, embedding_doc_ids, top_k=5):
    if not query.strip():
        return []

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    scores, indices = faiss_index.search(query_embedding, top_k)

    ranked_results = []

    for rank, index_position in enumerate(indices[0], start=1):
        if index_position == -1:
            continue

        doc_id = str(embedding_doc_ids[index_position])
        score = float(scores[0][rank - 1])

        ranked_results.append({
            "rank": rank,
            "doc_id": doc_id,
            "score": score
        })

    raw_text_by_doc_id = fetch_raw_texts(
        [result["doc_id"] for result in ranked_results]
    )

    for result in ranked_results:
        result["raw_text"] = raw_text_by_doc_id.get(
            result["doc_id"],
            "[RAW TEXT NOT FOUND]"
        )

    return ranked_results


def print_results(title, results):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"Score: {result['score']:.6f}")
        print(f"Raw Text: {result['raw_text']}")


def main():
    print("Loading Query Refinement Service...")
    refinement_service = QueryRefinementService(
        use_wordnet=False,
        enable_spelling_correction=True
    )

    print("\nLoading embedding metadata...")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    embedding_model_name = metadata["embedding_model"]

    print("Embedding model:", embedding_model_name)

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(embedding_model_name)

    print("\nLoading FAISS index...")
    faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
    print("FAISS vectors:", faiss_index.ntotal)

    print("\nLoading embedding doc_ids...")
    embedding_doc_ids = joblib.load(DOC_IDS_PATH)
    print("Embedding doc_ids:", len(embedding_doc_ids))

    test_queries = [
        "pyhon progaming",
        "how to ivestmant in stck market",
        "stor of kohinor diamnd",
        "best way to learn python",
        "what is information retrival"
    ]

    for query in test_queries:
        refinement_output = refinement_service.refine(query)

        original_query = refinement_output["original_query"]
        refined_query = refinement_output["refined_query"]
        expanded_query = refinement_output["expanded_query"]

        print("\n\n" + "#" * 100)
        print("Original Query:", original_query)
        print("Normalized Query:", refinement_output["normalized_query"])
        print("Corrected Query:", refinement_output["corrected_query"])
        print("Spelling Corrections:", refinement_output["spelling_corrections"])
        print("Processed Tokens:", refinement_output["processed_tokens"])
        print("Manual Expansions:", refinement_output["manual_expansions"])
        print("Refined Query:", refined_query)
        print("Expanded Query:", expanded_query)
        print("#" * 100)

        original_results = embedding_search(
            query=original_query,
            model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=TOP_K
        )

        refined_results = embedding_search(
            query=refined_query,
            model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=TOP_K
        )

        expanded_results = embedding_search(
            query=expanded_query,
            model=embedding_model,
            faiss_index=faiss_index,
            embedding_doc_ids=embedding_doc_ids,
            top_k=TOP_K
        )

        print_results("Original Query Results", original_results)
        print_results("Refined Query Results", refined_results)
        print_results("Expanded Query Results", expanded_results)


if __name__ == "__main__":
    main()

