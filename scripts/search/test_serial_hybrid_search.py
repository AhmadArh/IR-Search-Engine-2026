
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.serial_hybrid_search_service import SerialHybridSearchService


def print_results(title, results):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"Candidate Source: {result['candidate_source']}")
        print(f"Semantic Score: {result['semantic_score']:.6f}")
        print(f"Lexical RRF Score: {result['lexical_rrf_score']:.6f}")
        print(f"TF-IDF Rank: {result['tfidf_rank']}")
        print(f"BM25 Rank: {result['bm25_rank']}")
        print(f"Raw Text: {result['raw_text']}")


def main():
    service = SerialHybridSearchService(
        candidate_pool_size=500,
        max_candidates_for_rerank=1000
    )

    test_queries = [
        "story of kohinoor diamond",
        "how can I invest money in stocks",
        "best way to learn python",
        "what is information retrieval",
        "what is the stock market"
    ]

    candidate_sources = [
        "bm25",
        "tfidf",
        "union"
    ]

    for query in test_queries:
        print("\n\n" + "#" * 120)
        print("Query:", query)
        print("#" * 120)

        for candidate_source in candidate_sources:
            results = service.search(
                query=query,
                top_k=5,
                candidate_source=candidate_source
            )

            print_results(
                title=f"Serial Hybrid Results | Candidate Source = {candidate_source}",
                results=results
            )


if __name__ == "__main__":
    main()

