from pathlib import Path
import re
import sqlite3
from typing import Dict, List, Any, Optional

from services.embedding_search_service import EmbeddingSearchService
from services.mpnet_embedding_search_service import MPNetEmbeddingSearchService


class DualEmbeddingHybridSearchService:
    """
    Dual-Embedding Hybrid Search Service.

    Combines:
    - MiniLM Embedding Search
    - MPNet Embedding Search

    Fusion method:
    - Reciprocal Rank Fusion (RRF)

    Important:
    - Keeps all doc_ids.
    - Does not remove duplicate raw_text results.
    - Marks duplicate text only as metadata.
    - Fetches raw_text from SQLite by doc_id.
    """

    def __init__(
        self,
        project_root: Optional[Path] = None,
        db_path: Optional[Path] = None,
    ):
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        self.db_path = Path(db_path) if db_path else self.project_root / "data" / "ir_project.db"

        print("=" * 80)
        print("Loading Dual-Embedding Hybrid Search Service...")
        print(f"Project root: {self.project_root}")
        print(f"Database: {self.db_path}")

        print("Loading MiniLM Embedding Service...")
        self.minilm_service = EmbeddingSearchService()

        print("Loading MPNet Embedding Service...")
        self.mpnet_service = MPNetEmbeddingSearchService()

        print("Dual-Embedding Hybrid Search Service loaded successfully.")
        print("=" * 80)

    def _normalize_text_for_duplicate_check(self, text: str) -> str:
        text = text or ""
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)
        return text

    def _fetch_raw_texts(self, doc_ids: List[str]) -> Dict[str, str]:
        if not doc_ids:
            return {}

        placeholders = ",".join(["?"] * len(doc_ids))

        sql = f"""
        SELECT doc_id, raw_text
        FROM documents
        WHERE doc_id IN ({placeholders})
        """

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(sql, tuple(doc_ids))
            rows = cursor.fetchall()

        return {str(doc_id): raw_text for doc_id, raw_text in rows}

    def _normalize_service_results(self, raw_output: Any) -> List[Any]:
        """
        Normalize different service outputs into a list of result items.

        Supported outputs:
        - list/tuple: [dict, dict] or ["123", "456"]
        - dict with "results": {"results": [...]}
        - dict with "ranked_results": {"ranked_results": [...]}
        - dict with "documents": {"documents": [...]}
        - dict with "data": {"data": [...]}
        - single result dict with doc_id
        """
        if raw_output is None:
            return []

        if isinstance(raw_output, (list, tuple)):
            return list(raw_output)

        if isinstance(raw_output, dict):
            for key in ["results", "ranked_results", "documents", "data", "items"]:
                value = raw_output.get(key)
                if isinstance(value, (list, tuple)):
                    return list(value)

            # Some services may return only ranked_doc_ids_json decoded as a list under doc_ids.
            value = raw_output.get("doc_ids") or raw_output.get("ranked_doc_ids")
            if isinstance(value, (list, tuple)):
                return list(value)

            # Single result dictionary.
            if any(key in raw_output for key in ["doc_id", "document_id", "id"]):
                return [raw_output]

            # If it is only metadata like {"query": ..., "method": ...}, do not iterate keys.
            return []

        # Single doc_id as string/int.
        if isinstance(raw_output, (str, int)):
            return [raw_output]

        return []

    def _run_minilm_search(self, query: str, top_k: int) -> List[Any]:
        """
        Runs MiniLM search and normalizes output.
        """
        raw_output = None

        if hasattr(self.minilm_service, "search_doc_ids_only"):
            raw_output = self.minilm_service.search_doc_ids_only(query=query, top_k=top_k)
            normalized = self._normalize_service_results(raw_output)
            if normalized:
                return normalized

        try:
            raw_output = self.minilm_service.search(
                query=query,
                top_k=top_k,
                fetch_raw_text=False,
            )
        except TypeError:
            raw_output = self.minilm_service.search(
                query=query,
                top_k=top_k,
            )

        return self._normalize_service_results(raw_output)

    def _run_mpnet_search(self, query: str, top_k: int) -> List[Any]:
        """
        Runs MPNet search and normalizes output.
        """
        raw_output = None

        if hasattr(self.mpnet_service, "search_doc_ids_only"):
            raw_output = self.mpnet_service.search_doc_ids_only(query=query, top_k=top_k)
            normalized = self._normalize_service_results(raw_output)
            if normalized:
                return normalized

        raw_output = self.mpnet_service.search(
            query=query,
            top_k=top_k,
            fetch_raw_text=False,
            remove_duplicate_texts=False,
            candidate_pool_size=top_k,
        )

        return self._normalize_service_results(raw_output)

    def _extract_doc_id(self, result: Any) -> Optional[str]:
        """
        Extract doc_id from different result formats.

        Supported formats:
        - dict: {"doc_id": "...", "score": ...}
        - string: "12345"
        - int: 12345
        """
        if result is None:
            return None

        if isinstance(result, (str, int)):
            return str(result)

        if isinstance(result, dict):
            doc_id = (
                result.get("doc_id")
                or result.get("document_id")
                or result.get("id")
            )
            return str(doc_id) if doc_id is not None else None

        return None

    def _extract_score(self, result: Any) -> float:
        """
        Extract score if available.
        If result is only a doc_id string, score is not available.
        RRF mainly depends on rank, so this does not harm fusion.
        """
        if not isinstance(result, dict):
            return 0.0

        score = (
            result.get("score")
            or result.get("similarity")
            or result.get("embedding_score")
            or result.get("mpnet_score")
            or result.get("minilm_score")
            or 0.0
        )

        try:
            return float(score)
        except Exception:
            return 0.0

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_pool_size: int = 100,
        rrf_k: int = 60,
        minilm_weight: float = 1.0,
        mpnet_weight: float = 1.0,
        fetch_raw_text: bool = True,
    ) -> List[Dict[str, Any]]:
        query = (query or "").strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        top_k = int(top_k)
        candidate_pool_size = int(candidate_pool_size)
        rrf_k = int(rrf_k)

        candidate_pool_size = max(top_k, candidate_pool_size)

        minilm_results = self._run_minilm_search(query=query, top_k=candidate_pool_size)
        mpnet_results = self._run_mpnet_search(query=query, top_k=candidate_pool_size)

        fused: Dict[str, Dict[str, Any]] = {}

        for rank, result in enumerate(minilm_results, start=1):
            doc_id = self._extract_doc_id(result)
            if not doc_id:
                continue

            if doc_id not in fused:
                fused[doc_id] = {
                    "doc_id": doc_id,
                    "rrf_score": 0.0,
                    "minilm_rank": None,
                    "mpnet_rank": None,
                    "minilm_score": None,
                    "mpnet_score": None,
                }

            fused[doc_id]["rrf_score"] += minilm_weight * (1.0 / (rrf_k + rank))
            fused[doc_id]["minilm_rank"] = rank
            fused[doc_id]["minilm_score"] = self._extract_score(result)

        for rank, result in enumerate(mpnet_results, start=1):
            doc_id = self._extract_doc_id(result)
            if not doc_id:
                continue

            if doc_id not in fused:
                fused[doc_id] = {
                    "doc_id": doc_id,
                    "rrf_score": 0.0,
                    "minilm_rank": None,
                    "mpnet_rank": None,
                    "minilm_score": None,
                    "mpnet_score": None,
                }

            fused[doc_id]["rrf_score"] += mpnet_weight * (1.0 / (rrf_k + rank))
            fused[doc_id]["mpnet_rank"] = rank
            fused[doc_id]["mpnet_score"] = self._extract_score(result)

        ranked_results = sorted(
            fused.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )[:top_k]

        doc_ids = [item["doc_id"] for item in ranked_results]
        raw_text_map = self._fetch_raw_texts(doc_ids) if fetch_raw_text else {}

        final_results = []
        seen_texts: Dict[str, Dict[str, Any]] = {}

        for rank, item in enumerate(ranked_results, start=1):
            doc_id = item["doc_id"]
            raw_text = raw_text_map.get(doc_id, "")

            normalized_text = self._normalize_text_for_duplicate_check(raw_text)

            is_duplicate_text = False
            duplicate_of_rank = None
            duplicate_of_doc_id = None

            if normalized_text:
                if normalized_text in seen_texts:
                    is_duplicate_text = True
                    duplicate_of_rank = seen_texts[normalized_text]["rank"]
                    duplicate_of_doc_id = seen_texts[normalized_text]["doc_id"]
                else:
                    seen_texts[normalized_text] = {
                        "rank": rank,
                        "doc_id": doc_id,
                    }

            final_results.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "score": float(item["rrf_score"]),
                    "rrf_score": float(item["rrf_score"]),
                    "raw_text": raw_text if fetch_raw_text else "",
                    "model": "Dual-Embedding-Hybrid-RRF",
                    "retrieval_type": "dual_embedding_hybrid",
                    "query": query,

                    "minilm_rank": item["minilm_rank"],
                    "mpnet_rank": item["mpnet_rank"],
                    "minilm_score": item["minilm_score"],
                    "mpnet_score": item["mpnet_score"],

                    "rrf_k": rrf_k,
                    "candidate_pool_size": candidate_pool_size,
                    "minilm_weight": minilm_weight,
                    "mpnet_weight": mpnet_weight,

                    "is_duplicate_text": is_duplicate_text,
                    "duplicate_of_rank": duplicate_of_rank,
                    "duplicate_of_doc_id": duplicate_of_doc_id,
                }
            )

        return final_results

    def search_doc_ids_only(
        self,
        query: str,
        top_k: int = 100,
        candidate_pool_size: int = 100,
        rrf_k: int = 60,
        minilm_weight: float = 1.0,
        mpnet_weight: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """
        Lightweight search for official evaluation.
        Does not fetch raw_text.
        Does not remove duplicates.
        """
        return self.search(
            query=query,
            top_k=top_k,
            candidate_pool_size=candidate_pool_size,
            rrf_k=rrf_k,
            minilm_weight=minilm_weight,
            mpnet_weight=mpnet_weight,
            fetch_raw_text=False,
        )

    def warmup(self) -> Dict[str, Any]:
        test_query = "story of kohinoor diamond"
        results = self.search(
            query=test_query,
            top_k=1,
            candidate_pool_size=10,
            fetch_raw_text=False,
        )

        return {
            "status": "ok",
            "message": "Dual-Embedding Hybrid service warmed up successfully.",
            "test_query": test_query,
            "results_count": len(results),
        }

    def get_service_info(self) -> Dict[str, Any]:
        return {
            "service": "DualEmbeddingHybridSearchService",
            "models": [
                "MiniLM Embedding",
                "MPNet Embedding",
            ],
            "fusion": "Reciprocal Rank Fusion",
            "db_path": str(self.db_path),
        }


if __name__ == "__main__":
    service = DualEmbeddingHybridSearchService()

    test_query = "what is the stock market"
    results = service.search(
        query=test_query,
        top_k=5,
        candidate_pool_size=100,
        rrf_k=60,
        minilm_weight=1.0,
        mpnet_weight=1.0,
    )

    print(f"Query: {test_query}")
    print("=" * 100)

    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"MiniLM Rank: {result['minilm_rank']}")
        print(f"MPNet Rank: {result['mpnet_rank']}")
        print(f"Raw Text: {result['raw_text']}")

        if result.get("is_duplicate_text"):
            print(
                f"Duplicate Text: Yes | duplicate of rank "
                f"{result.get('duplicate_of_rank')} | doc_id "
                f"{result.get('duplicate_of_doc_id')}"
            )

        print("-" * 100)
