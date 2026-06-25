from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SearchSuggestionService:
    def __init__(self):
        self.suggestions_path = (
            PROJECT_ROOT
            / "models"
            / "search_suggestions"
            / "suggestions.json"
        )

        print("Loading search suggestions...")

        with open(
            self.suggestions_path,
            "r",
            encoding="utf-8"
        ) as f:
            self.suggestions = json.load(f)

        print(
            f"Loaded {len(self.suggestions)} prefixes."
        )

    def suggest(
        self,
        prefix: str,
        max_suggestions: int = 10
    ):
        if not prefix:
            return []

        prefix = prefix.lower().strip()

        matches = self.suggestions.get(
            prefix,
            []
        )

        return matches[:max_suggestions]

    def get_service_info(self):
        return {
            "service": "SearchSuggestionService",
            "prefixes_count": len(self.suggestions)
        }