import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.hybrid_search_service import HybridSearchService


def main():
    search_service = HybridSearchService(
        rrf_k=60,
        candidate_pool_size=100
    )

    query = input("\nEnter your search query: ")

    response = search_service.search(
        query=query,
        top_k=10,
        tfidf_weight=1.0,
        bm25_weight=1.0
    )

    print("\nOriginal Query:")
    print(response["query"])

    print("\nProcessed Query:")
    print(response["processed_query"])

    print("\nMethod:")
    print(response["method"])

    print("\nRRF k:")
    print(response["rrf_k"])

    print("\nCandidate pool size:")
    print(response["candidate_pool_size"])

    print("\nTop Hybrid Results:")
    print("=" * 100)

    if not response["results"]:
        print("No results found.")
        return

    for result in response["results"]:
        print("Rank:", result["rank"])
        print("doc_id:", result["doc_id"])
        print("rrf_score:", round(result["rrf_score"], 6))
        print("tfidf_rank:", result["tfidf_rank"])
        print("bm25_rank:", result["bm25_rank"])
        print("raw_text:", result["raw_text"])
        print("-" * 100)


if __name__ == "__main__":
    main()