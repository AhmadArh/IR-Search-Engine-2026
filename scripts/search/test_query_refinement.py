
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from services.query_refinement_service import QueryRefinementService


def main():
    refinement_service = QueryRefinementService(
        use_wordnet=False,
        enable_spelling_correction=True,
        max_wordnet_synonyms_per_token=2
    )

    print("\nQuery Refinement Test")
    print("=" * 100)
    print("Try examples:")
    print("- stcok invesment")
    print("- stck ivestmant")
    print("- pyhton progamming")
    print("- stor of kohinor diamnd")
    print("- how can I learn python programming")
    print("Type exit to stop.")
    print("=" * 100)

    while True:
        query = input("\nEnter query, or type exit: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Please enter a non-empty query.")
            continue

        result = refinement_service.refine(query)

        print("\nOriginal query:")
        print(result["original_query"])

        print("\nNormalized query:")
        print(result["normalized_query"])

        print("\nCorrected query:")
        print(result["corrected_query"])

        print("\nSpelling corrections:")
        if result["spelling_corrections"]:
            print(result["spelling_corrections"])
        else:
            print("No spelling corrections applied.")

        print("\nProcessed tokens:")
        print(result["processed_tokens"])

        print("\nManual expansions:")
        if result["manual_expansions"]:
            print(result["manual_expansions"])
        else:
            print("No manual expansions found.")

        print("\nWordNet expansions:")
        if result["wordnet_expansions"]:
            print(result["wordnet_expansions"])
        else:
            print("WordNet is disabled or no expansions found.")

        print("\nRefined query:")
        print(result["refined_query"])

        print("\nExpanded query:")
        print(result["expanded_query"])

        print("-" * 100)


if __name__ == "__main__":
    main()
