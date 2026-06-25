import re
from typing import Dict, List, Set

try:
    from nltk.corpus import wordnet as wn
except Exception:
    wn = None

from services.preprocessing_service import PreprocessingService


class QueryRefinementService:
    def __init__(
        self,
        use_wordnet: bool = True,
        max_wordnet_synonyms_per_token: int = 2
    ):
        """
        Query Refinement Service.

        Responsibilities:
        1. Normalize user query.
        2. Remove extra spaces.
        3. Apply project preprocessing.
        4. Expand important terms using a controlled synonym dictionary.
        5. Optionally add limited WordNet synonyms.
        """

        self.preprocessor = PreprocessingService(use_stemming=False)
        self.use_wordnet = use_wordnet
        self.max_wordnet_synonyms_per_token = max_wordnet_synonyms_per_token

        self.manual_expansion_dictionary: Dict[str, List[str]] = {
            "invest": ["investment", "finance", "market", "money"],
            "investment": ["invest", "finance", "market", "money"],
            "stock": ["stocks", "market", "trading", "shares"],
            "stocks": ["stock", "market", "trading", "shares"],
            "money": ["finance", "investment", "cash", "income"],

            "learn": ["study", "understand", "education", "course"],
            "study": ["learn", "education", "course", "training"],
            "python": ["programming", "coding", "software", "language"],
            "programming": ["coding", "software", "development", "python"],

            "job": ["career", "work", "employment", "salary"],
            "career": ["job", "work", "employment", "profession"],

            "india": ["indian"],
            "indian": ["india"],

            "kohinoor": ["diamond", "india", "britain"],
            "diamond": ["gem", "jewel", "kohinoor"],

            "best": ["top", "better", "recommended"],
            "way": ["method", "approach", "process"],
            "question": ["query", "ask", "answer"],
            "quora": ["question", "answer", "community"]
        }

    def normalize_query(self, query: str) -> str:
        if query is None:
            return ""

        query = query.strip()
        query = re.sub(r"\s+", " ", query)
        query = re.sub(r"[^\w\s?]", " ", query)
        query = re.sub(r"\s+", " ", query)

        return query.strip()

    def remove_duplicate_terms(self, terms: List[str]) -> List[str]:
        seen: Set[str] = set()
        unique_terms: List[str] = []

        for term in terms:
            term = term.strip().lower()

            if not term:
                continue

            if term not in seen:
                seen.add(term)
                unique_terms.append(term)

        return unique_terms

    def get_manual_expansions(self, tokens: List[str]) -> List[str]:
        expansions: List[str] = []

        for token in tokens:
            if token in self.manual_expansion_dictionary:
                expansions.extend(self.manual_expansion_dictionary[token])

        return self.remove_duplicate_terms(expansions)

    def get_wordnet_expansions(self, tokens: List[str]) -> List[str]:
        if not self.use_wordnet or wn is None:
            return []

        expansions: List[str] = []

        for token in tokens:
            token_expansions: List[str] = []

            try:
                synsets = wn.synsets(token)
            except LookupError:
                return []

            for synset in synsets[:2]:
                for lemma in synset.lemmas():
                    synonym = lemma.name().replace("_", " ").lower()

                    if synonym != token and synonym.isalpha():
                        token_expansions.append(synonym)

                    if len(token_expansions) >= self.max_wordnet_synonyms_per_token:
                        break

                if len(token_expansions) >= self.max_wordnet_synonyms_per_token:
                    break

            expansions.extend(token_expansions)

        return self.remove_duplicate_terms(expansions)

    def refine(self, query: str) -> Dict:
        original_query = query
        normalized_query = self.normalize_query(query)

        processed_query = self.preprocessor.preprocess(normalized_query)

        processed_tokens = [
            token for token in processed_query.split()
            if token.strip()
        ]

        manual_expansions = self.get_manual_expansions(processed_tokens)
        wordnet_expansions = self.get_wordnet_expansions(processed_tokens)

        all_expansions = self.remove_duplicate_terms(
            manual_expansions + wordnet_expansions
        )

        expanded_terms = self.remove_duplicate_terms(
            processed_tokens + all_expansions
        )

        refined_query = " ".join(processed_tokens)
        expanded_query = " ".join(expanded_terms)

        return {
            "original_query": original_query,
            "normalized_query": normalized_query,
            "processed_tokens": processed_tokens,
            "manual_expansions": manual_expansions,
            "wordnet_expansions": wordnet_expansions,
            "refined_query": refined_query,
            "expanded_query": expanded_query
        }