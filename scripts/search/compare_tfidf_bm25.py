import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService


REPORTS_DIR = Path("reports/search_tests")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def build_comparison_report(query, tfidf_response, bm25_response):
    tfidf_results = tfidf_response["results"]
    bm25_results = bm25_response["results"]

    tfidf_doc_ids = [result["doc_id"] for result in tfidf_results]
    bm25_doc_ids = [result["doc_id"] for result in bm25_results]

    common_doc_ids = list(set(tfidf_doc_ids) & set(bm25_doc_ids))

    comparison_rows = []

    max_len = max(len(tfidf_results), len(bm25_results))

    for i in range(max_len):
        tfidf_item = tfidf_results[i] if i < len(tfidf_results) else None
        bm25_item = bm25_results[i] if i < len(bm25_results) else None

        comparison_rows.append({
            "rank": i + 1,
            "tfidf": {
                "doc_id": tfidf_item["doc_id"] if tfidf_item else None,
                "score": tfidf_item["score"] if tfidf_item else None,
                "raw_text": tfidf_item["raw_text"] if tfidf_item else None,
            },
            "bm25": {
                "doc_id": bm25_item["doc_id"] if bm25_item else None,
                "score": bm25_item["score"] if bm25_item else None,
                "raw_text": bm25_item["raw_text"] if bm25_item else None,
            }
        })

    report = {
        "query": query,
        "tfidf_processed_query": tfidf_response["processed_query"],
        "bm25_processed_query": bm25_response["processed_query"],
        "top_k": max_len,
        "tfidf_doc_ids": tfidf_doc_ids,
        "bm25_doc_ids": bm25_doc_ids,
        "common_doc_ids_count": len(common_doc_ids),
        "common_doc_ids": common_doc_ids,
        "comparison": comparison_rows,
        "note": (
            "TF-IDF and BM25 scores are not directly comparable because they are "
            "on different scales. Compare rankings or use rank-based fusion such as RRF later."
        ),
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    return report


def print_side_by_side(report):
    print("\nOriginal Query:")
    print(report["query"])

    print("\nTF-IDF Processed Query:")
    print(report["tfidf_processed_query"])

    print("\nBM25 Processed Query:")
    print(report["bm25_processed_query"])

    print("\nCommon documents in top results:", report["common_doc_ids_count"])
    print("=" * 120)

    for row in report["comparison"]:
        rank = row["rank"]
        tfidf = row["tfidf"]
        bm25 = row["bm25"]

        print(f"\nRank {rank}")
        print("-" * 120)

        print("TF-IDF:")
        print("doc_id:", tfidf["doc_id"])
        print("score:", round(tfidf["score"], 6) if tfidf["score"] is not None else None)
        print("text:", tfidf["raw_text"])

        print("\nBM25:")
        print("doc_id:", bm25["doc_id"])
        print("score:", round(bm25["score"], 6) if bm25["score"] is not None else None)
        print("text:", bm25["raw_text"])

    print("\n" + "=" * 120)
    print("Important note:")
    print(report["note"])


def save_report(report):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = REPORTS_DIR / f"tfidf_bm25_comparison_{timestamp}.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    return output_path


def main():
    print("Loading TF-IDF service...")
    tfidf_service = TfidfSearchService()

    print("\nLoading BM25 service...")
    bm25_service = BM25SearchService()

    query = input("\nEnter your search query: ")

    print("\nSearching with TF-IDF...")
    tfidf_response = tfidf_service.search(query, top_k=10)

    print("Searching with BM25...")
    bm25_response = bm25_service.search(query, top_k=10)

    report = build_comparison_report(
        query=query,
        tfidf_response=tfidf_response,
        bm25_response=bm25_response
    )

    print_side_by_side(report)

    output_path = save_report(report)

    print("\nComparison report saved to:")
    print(output_path)


if __name__ == "__main__":
    main()