from pathlib import Path
import importlib
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple


class FourModelHybridSearchService:
    """
    Four-Model Hybrid Search Service.

    Combines:
    - TF-IDF lexical retrieval
    - BM25 lexical retrieval
    - MiniLM semantic retrieval
    - MPNet semantic retrieval

    Fusion:
    - Weighted Reciprocal Rank Fusion (Weighted RRF)

    Important:
    - Keeps all doc_ids.
    - Does not remove duplicate raw_text results.
    - Marks duplicate text only as metadata.
    - Fetches original raw_text from SQLite by doc_id.
    """

    def __init__(
        self,
        project_root: Optional[Path] = None,
        db_path: Optional[Path] = None,
    ):
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        self.db_path = Path(db_path) if db_path else self.project_root / "data" / "ir_project.db"

        print("=" * 80)
        print("Loading Four-Model Hybrid Search Service...")
        print(f"Project root: {self.project_root}")
        print(f"Database: {self.db_path}")

        print("Loading TF-IDF Search Service...")
        self.tfidf_service = self._load_service(
            module_name="services.tfidf_search_service",
            possible_class_names=[
                "TFIDFSearchService",
                "TfidfSearchService",
                "TfIdfSearchService",
                "TfidfSearch",
            ],
        )

        print("Loading BM25 Search Service...")
        self.bm25_service = self._load_service(
            module_name="services.bm25_search_service",
            possible_class_names=[
                "BM25SearchService",
                "Bm25SearchService",
                "BM25Service",
                "BM25Search",
            ],
        )

        print("Loading MiniLM Embedding Search Service...")
        self.minilm_service = self._load_service(
            module_name="services.embedding_search_service",
            possible_class_names=[
                "EmbeddingSearchService",
                "MiniLMEmbeddingSearchService",
                "EmbeddingService",
            ],
        )

        print("Loading MPNet Embedding Search Service...")
        self.mpnet_service = self._load_service(
            module_name="services.mpnet_embedding_search_service",
            possible_class_names=[
                "MPNetEmbeddingSearchService",
                "MpnetEmbeddingSearchService",
                "MPNetSearchService",
            ],
        )

        print("Four-Model Hybrid Search Service loaded successfully.")
        print("=" * 80)

    def _load_service(
        self,
        module_name: str,
        possible_class_names: List[str],
    ) -> Any:
        """
        Dynamically load a service class to avoid problems caused by different class naming.
        """
        module = importlib.import_module(module_name)

        for class_name in possible_class_names:
            if hasattr(module, class_name):
                service_class = getattr(module, class_name)
                return service_class()

        available_classes = [
            name
            for name in dir(module)
            if name.endswith("Service") or name.endswith("Search")
        ]

        raise ImportError(
            f"Could not find a known service class in {module_name}.\n"
            f"Tried: {possible_class_names}\n"
            f"Available possible classes: {available_classes}"
        )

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
        - dict with "doc_ids": {"doc_ids": [...]}
        - single result dict with doc_id
        """
        if raw_output is None:
            return []

        if isinstance(raw_output, (list, tuple)):
            return list(raw_output)

        if isinstance(raw_output, dict):
            for key in [
                "results",
                "ranked_results",
                "documents",
                "data",
                "items",
                "doc_ids",
                "ranked_doc_ids",
            ]:
                value = raw_output.get(key)
                if isinstance(value, (list, tuple)):
                    return list(value)

            if any(key in raw_output for key in ["doc_id", "document_id", "id"]):
                return [raw_output]

            # Prevent metadata keys like query/method/model from being treated as doc_ids.
            return []

        if isinstance(raw_output, (str, int)):
            return [raw_output]

        return []

    def _extract_doc_id(self, result: Any) -> Optional[str]:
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
        if not isinstance(result, dict):
            return 0.0

        score = (
            result.get("score")
            or result.get("similarity")
            or result.get("tfidf_score")
            or result.get("bm25_score")
            or result.get("embedding_score")
            or result.get("minilm_score")
            or result.get("mpnet_score")
            or 0.0
        )

        try:
            return float(score)
        except Exception:
            return 0.0

    def _run_search_service(
        self,
        service: Any,
        query: str,
        top_k: int,
        service_name: str,
    ) -> List[Any]:
        """
        Run any retrieval service robustly and normalize its output.
        """
        raw_output = None

        if hasattr(service, "search_doc_ids_only"):
            try:
                raw_output = service.search_doc_ids_only(query=query, top_k=top_k)
                normalized = self._normalize_service_results(raw_output)
                if normalized:
                    return normalized
            except TypeError:
                pass

        if hasattr(service, "search"):
            attempts = [
                lambda: service.search(query=query, top_k=top_k, fetch_raw_text=False),
                lambda: service.search(query=query, top_k=top_k),
                lambda: service.search(query, top_k),
                lambda: service.search(query),
            ]

            for attempt in attempts:
                try:
                    raw_output = attempt()
                    normalized = self._normalize_service_results(raw_output)
                    if normalized:
                        return normalized
                except TypeError:
                    continue

        print(f"Warning: {service_name} returned no normalized results.")
        return []

    def _add_rrf_results(
        self,
        fused: Dict[str, Dict[str, Any]],
        results: List[Any],
        model_key: str,
        rank_key: str,
        score_key: str,
        weight: float,
        rrf_k: int,
    ) -> None:
        for rank, result in enumerate(results, start=1):
            doc_id = self._extract_doc_id(result)

            if not doc_id:
                continue

            if doc_id not in fused:
                fused[doc_id] = {
                    "doc_id": doc_id,
                    "rrf_score": 0.0,
                    "tfidf_rank": None,
                    "bm25_rank": None,
                    "minilm_rank": None,
                    "mpnet_rank": None,
                    "tfidf_score": None,
                    "bm25_score": None,
                    "minilm_score": None,
                    "mpnet_score": None,
                    "appeared_in": [],
                }

            fused[doc_id]["rrf_score"] += weight * (1.0 / (rrf_k + rank))
            fused[doc_id][rank_key] = rank
            fused[doc_id][score_key] = self._extract_score(result)

            if model_key not in fused[doc_id]["appeared_in"]:
                fused[doc_id]["appeared_in"].append(model_key)

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_pool_size: int = 100,
        rrf_k: int = 60,
        tfidf_weight: float = 0.5,
        bm25_weight: float = 0.7,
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

        tfidf_results = self._run_search_service(
            service=self.tfidf_service,
            query=query,
            top_k=candidate_pool_size,
            service_name="TF-IDF",
        )

        bm25_results = self._run_search_service(
            service=self.bm25_service,
            query=query,
            top_k=candidate_pool_size,
            service_name="BM25",
        )

        minilm_results = self._run_search_service(
            service=self.minilm_service,
            query=query,
            top_k=candidate_pool_size,
            service_name="MiniLM",
        )

        mpnet_results = self._run_search_service(
            service=self.mpnet_service,
            query=query,
            top_k=candidate_pool_size,
            service_name="MPNet",
        )

        fused: Dict[str, Dict[str, Any]] = {}

        self._add_rrf_results(
            fused=fused,
            results=tfidf_results,
            model_key="TF-IDF",
            rank_key="tfidf_rank",
            score_key="tfidf_score",
            weight=tfidf_weight,
            rrf_k=rrf_k,
        )

        self._add_rrf_results(
            fused=fused,
            results=bm25_results,
            model_key="BM25",
            rank_key="bm25_rank",
            score_key="bm25_score",
            weight=bm25_weight,
            rrf_k=rrf_k,
        )

        self._add_rrf_results(
            fused=fused,
            results=minilm_results,
            model_key="MiniLM",
            rank_key="minilm_rank",
            score_key="minilm_score",
            weight=minilm_weight,
            rrf_k=rrf_k,
        )

        self._add_rrf_results(
            fused=fused,
            results=mpnet_results,
            model_key="MPNet",
            rank_key="mpnet_rank",
            score_key="mpnet_score",
            weight=mpnet_weight,
            rrf_k=rrf_k,
        )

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
                    "model": "Four-Model-Hybrid-RRF",
                    "retrieval_type": "four_model_hybrid",
                    "query": query,

                    "tfidf_rank": item["tfidf_rank"],
                    "bm25_rank": item["bm25_rank"],
                    "minilm_rank": item["minilm_rank"],
                    "mpnet_rank": item["mpnet_rank"],

                    "tfidf_score": item["tfidf_score"],
                    "bm25_score": item["bm25_score"],
                    "minilm_score": item["minilm_score"],
                    "mpnet_score": item["mpnet_score"],

                    "appeared_in": item["appeared_in"],

                    "rrf_k": rrf_k,
                    "candidate_pool_size": candidate_pool_size,
                    "tfidf_weight": tfidf_weight,
                    "bm25_weight": bm25_weight,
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
        tfidf_weight: float = 0.5,
        bm25_weight: float = 0.7,
        minilm_weight: float = 1.0,
        mpnet_weight: float = 1.0,
    ) -> List[Dict[str, Any]]:
        return self.search(
            query=query,
            top_k=top_k,
            candidate_pool_size=candidate_pool_size,
            rrf_k=rrf_k,
            tfidf_weight=tfidf_weight,
            bm25_weight=bm25_weight,
            minilm_weight=minilm_weight,
            mpnet_weight=mpnet_weight,
            fetch_raw_text=False,
        )

    def warmup(self) -> Dict[str, Any]:
        test_query = "story of kohinoor diamond"
        results = self.search(
            query=test_query,
            top_k=1,
            candidate_pool_size=20,
            fetch_raw_text=False,
        )

        return {
            "status": "ok",
            "message": "Four-Model Hybrid service warmed up successfully.",
            "test_query": test_query,
            "results_count": len(results),
        }

    def get_service_info(self) -> Dict[str, Any]:
        return {
            "service": "FourModelHybridSearchService",
            "models": [
                "TF-IDF",
                "BM25",
                "MiniLM Embedding",
                "MPNet Embedding",
            ],
            "fusion": "Weighted Reciprocal Rank Fusion",
            "default_weights": {
                "TF-IDF": 0.5,
                "BM25": 0.7,
                "MiniLM": 1.0,
                "MPNet": 1.0,
            },
            "db_path": str(self.db_path),
        }


if __name__ == "__main__":
    service = FourModelHybridSearchService()

    test_query = "what is the stock market"
    results = service.search(
        query=test_query,
        top_k=5,
        candidate_pool_size=100,
        rrf_k=60,
        tfidf_weight=0.5,
        bm25_weight=0.7,
        minilm_weight=1.0,
        mpnet_weight=1.0,
        fetch_raw_text=True,
    )

    print(f"Query: {test_query}")
    print("=" * 100)

    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"TF-IDF Rank: {result['tfidf_rank']}")
        print(f"BM25 Rank: {result['bm25_rank']}")
        print(f"MiniLM Rank: {result['minilm_rank']}")
        print(f"MPNet Rank: {result['mpnet_rank']}")
        print(f"Appeared In: {', '.join(result['appeared_in'])}")
        print(f"Raw Text: {result['raw_text']}")

        if result.get("is_duplicate_text"):
            print(
                f"Duplicate Text: Yes | duplicate of rank "
                f"{result.get('duplicate_of_rank')} | doc_id "
                f"{result.get('duplicate_of_doc_id')}"
            )

        print("-" * 100)
