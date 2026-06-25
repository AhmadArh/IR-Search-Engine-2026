from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from services.mpnet_embedding_search_service import MPNetEmbeddingSearchService


def print_results(query, results):
    print("=" * 100)
    print(f"Query: {query}")
    print("=" * 100)

    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Original Rank: {result.get('original_rank', result['rank'])}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"Score: {result['score']:.6f}")
        print(f"MPNet Rank: {result.get('mpnet_rank')}")
        print(f"MPNet Score: {result.get('mpnet_score'):.6f}")
        print(f"Model: {result['model']}")
        print(f"Raw Text: {result['raw_text']}")

        if result.get("is_duplicate_text"):
            print(
                f"Duplicate Text: Yes | duplicate of rank "
                f"{result.get('duplicate_of_rank')} | doc_id "
                f"{result.get('duplicate_of_doc_id')}"
            )
        else:
            print("Duplicate Text: No")

        print("-" * 100)


def main():
    service = MPNetEmbeddingSearchService()

    print("Service Info:")
    service_info = service.get_service_info()
    print(service_info["service"])
    print("FAISS vectors:", service_info["faiss_vectors"])
    print("Doc IDs:", service_info["doc_ids_count"])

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
        # Important:
        # remove_duplicate_texts=False keeps all doc_ids in the result.
        # This preserves ranking correctness and does not harm qrels evaluation.
        # Duplicate texts are only marked using is_duplicate_text metadata.
        results = service.search(
            query=query,
            top_k=5,
            fetch_raw_text=True,
            remove_duplicate_texts=False,
            candidate_pool_size=5,
        )

        print_results(query, results)


if __name__ == "__main__":
    main()
    