from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from services.four_model_hybrid_search_service import FourModelHybridSearchService


def print_results(query, results):
    print("=" * 100)
    print(f"Query: {query}")
    print("=" * 100)

    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"TF-IDF Rank: {result['tfidf_rank']}")
        print(f"BM25 Rank: {result['bm25_rank']}")
        print(f"MiniLM Rank: {result['minilm_rank']}")
        print(f"MPNet Rank: {result['mpnet_rank']}")
        print(f"Appeared In: {', '.join(result['appeared_in'])}")
        print(f"Model: {result['model']}")
        print(f"Raw Text: {result['raw_text']}")

        # Do not print "Duplicate Text: No".
        # Print duplicate information only when duplicated text appears.
        if result.get("is_duplicate_text"):
            print(
                f"Duplicate Text: Yes | duplicate of rank "
                f"{result.get('duplicate_of_rank')} | doc_id "
                f"{result.get('duplicate_of_doc_id')}"
            )

        print("-" * 100)


def main():
    service = FourModelHybridSearchService()

    print("Service Info:")
    print(service.get_service_info())

    print("=" * 100)
    print("Warmup:")
    print(service.warmup())

    test_queries = [
        "story of kohinoor diamond",
        "how can I invest money in stocks",
        "best way to learn python",
        "what is information retrieval",
        "what is the stock market",
    ]

    for query in test_queries:
        results = service.search(
            query=query,
            top_k=5,
            candidate_pool_size=100,
            rrf_k=60,
            tfidf_weight=0.5,
            bm25_weight=0.7,
            minilm_weight=1.0,
            mpnet_weight=1.0,
            fetch_raw_text=True,
        )

        print_results(query, results)


if __name__ == "__main__":
    main()
