import re
from collections import Counter
from typing import Dict, List, Any, Set


class SessionHistoryService:
    """
    Improved Session History Query Weighting Service.

    This service keeps track of previous user queries in the current session,
    extracts important terms, checks whether the current query is related to
    the previous session context, and only then expands the query.

    Main improvement:
    - Prevents topic drift.
    - If the user changes the topic, history is skipped and can be reset.
    """

    def __init__(
        self,
        max_history_queries: int = 5,
        max_history_terms: int = 8,
        min_token_length: int = 3,
        lexical_repeat_factor: int = 2,
        min_similarity_threshold: float = 0.12,
    ):
        self.max_history_queries = max_history_queries
        self.max_history_terms = max_history_terms
        self.min_token_length = min_token_length
        self.lexical_repeat_factor = lexical_repeat_factor
        self.min_similarity_threshold = min_similarity_threshold

        self.stopwords = {
            "the", "is", "are", "was", "were", "be", "been", "being",
            "a", "an", "and", "or", "of", "to", "in", "on", "for",
            "with", "about", "from", "by", "as", "at", "this", "that",
            "these", "those", "it", "its", "i", "you", "he", "she",
            "we", "they", "me", "my", "your", "our", "their",
            "what", "why", "how", "when", "where", "which", "who",
            "do", "does", "did", "can", "could", "should", "would",
            "best", "way", "ways", "thing", "things"
        }

        # These terms usually indicate that the current query depends on context.
        # Example:
        # History: how to invest in stock market
        # Current: best apps
        # The word "apps" is generic, so using history is useful.
        self.generic_followup_terms = {
            "app", "apps", "tool", "tools", "site", "sites", "website",
            "websites", "platform", "platforms", "guide", "tips",
            "examples", "example", "resources", "resource", "books",
            "book", "course", "courses", "tutorial", "tutorials",
            "beginner", "beginners", "steps", "methods", "method",
            "options", "option", "recommendation", "recommendations"
        }

        self.generic_followup_phrases = {
            "best", "top", "good", "better", "recommend", "recommended",
            "which one", "what about", "how about"
        }

    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []

        text = text.lower()
        tokens = re.findall(r"[a-zA-Z0-9]+", text)

        clean_tokens = []
        for token in tokens:
            if len(token) < self.min_token_length:
                continue
            if token in self.stopwords:
                continue
            clean_tokens.append(token)

        return clean_tokens

    def _history_token_set(self, history_queries: List[str]) -> Set[str]:
        tokens = []
        for query in history_queries[-self.max_history_queries:]:
            tokens.extend(self._tokenize(query))
        return set(tokens)

    def _is_generic_followup(self, current_query: str, current_tokens: Set[str]) -> bool:
        """
        Detect short/generic follow-up queries that need previous context.

        Examples:
        - best apps
        - beginner guide
        - good tools
        - recommended platforms
        """
        raw_query = (current_query or "").lower().strip()

        if not current_tokens:
            return False

        is_short_query = len(current_tokens) <= 3
        has_generic_token = bool(current_tokens.intersection(self.generic_followup_terms))
        has_generic_phrase = any(phrase in raw_query for phrase in self.generic_followup_phrases)

        return is_short_query and (has_generic_token or has_generic_phrase)

    def extract_important_terms(self, history_queries: List[str]) -> List[str]:
        """
        Extract important terms from previous session queries.
        Recent queries are given higher weight.
        """
        if not history_queries:
            return []

        weighted_terms = []
        recent_history = history_queries[-self.max_history_queries:]

        for index, query in enumerate(recent_history):
            tokens = self._tokenize(query)

            # More recent queries get higher weight
            recency_weight = index + 1

            for token in tokens:
                weighted_terms.extend([token] * recency_weight)

        term_counts = Counter(weighted_terms)

        important_terms = [
            term for term, _ in term_counts.most_common(self.max_history_terms)
        ]

        return important_terms

    def compute_topic_similarity(
        self,
        current_query: str,
        history_queries: List[str]
    ) -> Dict[str, Any]:
        """
        Compute a simple lexical topic similarity between the current query
        and previous session history.

        This is intentionally lightweight and fast.
        """
        current_tokens = set(self._tokenize(current_query))
        history_tokens = self._history_token_set(history_queries)

        if not current_tokens or not history_tokens:
            return {
                "similarity_score": 0.0,
                "overlap_terms": [],
                "current_tokens": list(current_tokens),
                "history_tokens": list(history_tokens),
            }

        overlap_terms = sorted(current_tokens.intersection(history_tokens))
        union_terms = current_tokens.union(history_tokens)

        similarity_score = len(overlap_terms) / max(len(union_terms), 1)

        return {
            "similarity_score": similarity_score,
            "overlap_terms": overlap_terms,
            "current_tokens": sorted(current_tokens),
            "history_tokens": sorted(history_tokens),
        }

    def should_use_history(
        self,
        current_query: str,
        history_queries: List[str]
    ) -> Dict[str, Any]:
        """
        Decide whether session history should be used.

        Use history if:
        - The current query overlaps with previous history.
        - The similarity score is high enough.
        - The query is a short generic follow-up.
        """
        current_query = (current_query or "").strip()

        if not current_query:
            return {
                "use_history": False,
                "decision": "skipped",
                "reason": "Empty current query.",
                "reason_code": "empty_query",
                "should_reset_history": False,
                "similarity_score": 0.0,
                "overlap_terms": [],
                "is_generic_followup": False,
            }

        if not history_queries:
            return {
                "use_history": False,
                "decision": "skipped",
                "reason": "No previous session queries are available.",
                "reason_code": "no_history",
                "should_reset_history": False,
                "similarity_score": 0.0,
                "overlap_terms": [],
                "is_generic_followup": False,
            }

        similarity_info = self.compute_topic_similarity(current_query, history_queries)
        current_tokens = set(similarity_info["current_tokens"])
        similarity_score = similarity_info["similarity_score"]
        overlap_terms = similarity_info["overlap_terms"]

        is_generic_followup = self._is_generic_followup(current_query, current_tokens)

        if overlap_terms:
            return {
                "use_history": True,
                "decision": "used",
                "reason": "Current query overlaps with previous session context.",
                "reason_code": "overlap",
                "should_reset_history": False,
                "similarity_score": similarity_score,
                "overlap_terms": overlap_terms,
                "is_generic_followup": is_generic_followup,
            }

        if similarity_score >= self.min_similarity_threshold:
            return {
                "use_history": True,
                "decision": "used",
                "reason": "Current query is similar enough to previous session context.",
                "reason_code": "similarity",
                "should_reset_history": False,
                "similarity_score": similarity_score,
                "overlap_terms": overlap_terms,
                "is_generic_followup": is_generic_followup,
            }

        if is_generic_followup:
            return {
                "use_history": True,
                "decision": "used",
                "reason": "Current query looks like a short generic follow-up, so session context is useful.",
                "reason_code": "generic_followup",
                "should_reset_history": False,
                "similarity_score": similarity_score,
                "overlap_terms": overlap_terms,
                "is_generic_followup": True,
            }

        return {
            "use_history": False,
            "decision": "skipped",
            "reason": "Topic appears unrelated to previous session context. History was skipped to avoid topic drift.",
            "reason_code": "topic_shift",
            "should_reset_history": True,
            "similarity_score": similarity_score,
            "overlap_terms": overlap_terms,
            "is_generic_followup": False,
        }

    def build_contextual_query(
        self,
        current_query: str,
        history_queries: List[str],
        mode: str = "embedding"
    ) -> Dict[str, Any]:
        """
        Build a contextual query using session history only when appropriate.

        mode:
        - embedding: add history terms once to avoid semantic dilution.
        - lexical: repeat history terms to increase weight for TF-IDF/BM25.
        - hybrid: moderate expansion suitable for hybrid search.
        """
        current_query = (current_query or "").strip()
        history_queries = history_queries or []

        decision_info = self.should_use_history(
            current_query=current_query,
            history_queries=history_queries
        )

        if not decision_info["use_history"]:
            return {
                "original_query": current_query,
                "history_queries": history_queries[-self.max_history_queries:],
                "history_terms": [],
                "contextual_query": current_query,
                "mode": mode,
                **decision_info,
            }

        history_terms = self.extract_important_terms(history_queries)
        current_tokens = set(self._tokenize(current_query))

        # Avoid adding terms already present in the current query
        new_history_terms = [
            term for term in history_terms
            if term not in current_tokens
        ]

        if mode == "lexical":
            weighted_history_terms = []
            for term in new_history_terms:
                weighted_history_terms.extend([term] * self.lexical_repeat_factor)
        elif mode == "hybrid":
            weighted_history_terms = new_history_terms[:]
        else:
            weighted_history_terms = new_history_terms[:]

        contextual_query = " ".join(
            [current_query] + weighted_history_terms
        ).strip()

        return {
            "original_query": current_query,
            "history_queries": history_queries[-self.max_history_queries:],
            "history_terms": new_history_terms,
            "contextual_query": contextual_query,
            "mode": mode,
            **decision_info,
        }

    def update_history(
        self,
        history_queries: List[str],
        current_query: str,
        reset_history: bool = False
    ) -> List[str]:
        """
        Add current query to history and keep only recent queries.

        If reset_history=True, the old history is discarded because the user
        appears to have changed the topic.
        """
        history_queries = history_queries or []
        current_query = (current_query or "").strip()

        if not current_query:
            return history_queries[-self.max_history_queries:]

        if reset_history:
            return [current_query]

        # Avoid duplicate consecutive queries
        if not history_queries or history_queries[-1] != current_query:
            history_queries.append(current_query)

        return history_queries[-self.max_history_queries:]

    def clear_history(self) -> List[str]:
        return []