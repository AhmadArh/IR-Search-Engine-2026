import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.embedding_search_service import EmbeddingSearchService


def main():
    search_service = EmbeddingSearchService()

    query = input("\nEnter your search query: ")

    response = search_service.search(
        query=query,
        top_k=10
    )

    print("\nQuery:")
    print(response["query"])

    print("\nMethod:")
    print(response["method"])

    print("\nEmbedding model:")
    print(response["embedding_model"])

    print("\nIndexed documents count:")
    print(response["indexed_documents_count"])

    print("\nTop Embedding Results:")
    print("=" * 100)

    if not response["results"]:
        print("No results found.")
        return

    for result in response["results"]:
        print("Rank:", result["rank"])
        print("doc_id:", result["doc_id"])
        print("score:", round(result["score"], 6))
        print("raw_text:", result["raw_text"])
        print("-" * 100)


if __name__ == "__main__":
    main()