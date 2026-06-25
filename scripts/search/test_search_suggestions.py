from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from services.search_suggestion_service import (
    SearchSuggestionService
)


def main():
    service = SearchSuggestionService()

    while True:
        prefix = input(
            "\nPrefix (or exit): "
        ).strip()

        if prefix.lower() == "exit":
            break

        suggestions = service.suggest(
            prefix,
            max_suggestions=10
        )

        print("\nSuggestions:")

        for i, suggestion in enumerate(
            suggestions,
            start=1
        ):
            print(
                f"{i}. {suggestion}"
            )


if __name__ == "__main__":
    main()