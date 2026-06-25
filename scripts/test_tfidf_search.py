import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from services.tfidf_search_service import TfidfSearchService


def main():
    search_service = TfidfSearchService()

    query = input("\nEnter your search query: ")

    response = search_service.search(query, top_k=10)

    print("\nOriginal Query:")
    print(response["query"])

    print("\nProcessed Query:")
    print(response["processed_query"])

    print("\nTop Results:")
    print("=" * 80)

    if not response["results"]:
        print("No results found.")
        return

    for result in response["results"]:
        print("Rank:", result["rank"])
        print("doc_id:", result["doc_id"])
        print("score:", round(result["score"], 6))
        print("raw_text:", result["raw_text"])
        print("-" * 80)


if __name__ == "__main__":
    main()