import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.inverted_index_service import InvertedIndexService


def print_results(response):
    print("\nQuery:")
    print(response["query"])

    print("\nProcessed tokens:")
    print(response["processed_tokens"])

    print("\nMethod:")
    print(response["method"])

    print("\nResults:")
    print("=" * 100)

    if not response["results"]:
        print("No results found.")
        return

    for result in response["results"]:
        print("Rank:", result["rank"])
        print("doc_id:", result["doc_id"])
        print("score:", result["score"])
        print("matched_terms:", result["matched_terms"])
        print("document_length:", result["document_length"])
        print("raw_text:", result["raw_text"])
        print("-" * 100)


def main():
    service = InvertedIndexService()

    query = input("\nEnter query: ")

    print("\n1. Query Explanation")
    explanation = service.explain_query_terms(query)

    print("Original query:", explanation["query"])
    print("Processed tokens:", explanation["processed_tokens"])

    for term_info in explanation["terms"]:
        print(
            f"term='{term_info['term']}', "
            f"document_frequency={term_info['document_frequency']}, "
            f"sample_postings={term_info['sample_postings'][:3]}"
        )

    print("\n2. OR Candidate Generation")
    or_response = service.candidate_generation_or(
        query=query,
        top_k=10
    )
    print_results(or_response)

    print("\n3. Boolean AND Search")
    and_response = service.boolean_and_search(
        query=query,
        top_k=10
    )
    print_results(and_response)


if __name__ == "__main__":
    main()