from pathlib import Path
import json
import re
import sqlite3
from typing import Dict, List, Any, Optional

import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer


class MPNetEmbeddingSearchService:
    """
    Improved MPNet Embedding Search Service.

    Features:
    - Uses sentence-transformers/all-mpnet-base-v2.
    - Loads full FAISS index built on 522,931 documents.
    - Fetches original raw_text from SQLite by doc_id.
    - Keeps duplicate raw_text results by default to preserve ranking correctness.
    - Marks duplicate raw_text results using metadata fields instead of deleting them.
    - Supports optional duplicate removal only when explicitly requested.
    - Supports lightweight doc-id-only search for hybrid fusion and official evaluation.
    - Tries offline/local model loading first after the model is cached.
    """

    def __init__(
        self,
        project_root: Optional[Path] = None,
        index_dir: Optional[Path] = None,
        db_path: Optional[Path] = None,
        prefer_local_model: bool = True,
    ):
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]

        self.index_dir = Path(index_dir) if index_dir else self.project_root / "models" / "embeddings_mpnet"
        self.db_path = Path(db_path) if db_path else self.project_root / "data" / "ir_project.db"

        self.metadata_path = self.index_dir / "metadata.json"
        self.faiss_index_path = self.index_dir / "faiss.index"
        self.doc_ids_path = self.index_dir / "embedding_doc_ids.joblib"

        self.prefer_local_model = prefer_local_model

        self.metadata: Dict[str, Any] = {}
        self.model_name: str = "sentence-transformers/all-mpnet-base-v2"

        self.model = None
        self.index = None
        self.doc_ids: List[str] = []

        self._load()

    def _validate_files(self) -> None:
        required_files = [
            self.metadata_path,
            self.faiss_index_path,
            self.doc_ids_path,
            self.db_path,
        ]

        missing_files = [str(path) for path in required_files if not path.exists()]

        if missing_files:
            raise FileNotFoundError(
                "Missing required MPNet search files:\n" + "\n".join(missing_files)
            )

    def _load_metadata(self) -> None:
        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        self.model_name = self.metadata.get(
            "model_name",
            "sentence-transformers/all-mpnet-base-v2",
        )

    def _load_model(self) -> None:
        """
        Try loading from local Hugging Face cache first.
        If local loading fails, fall back to normal loading.
        """
        if self.prefer_local_model:
            try:
                print("Trying to load MPNet model from local cache...")
                self.model = SentenceTransformer(
                    self.model_name,
                    local_files_only=True,
                )
                print("MPNet model loaded from local cache.")
                return
            except TypeError:
                print("local_files_only is not supported by this SentenceTransformer version. Falling back.")
            except Exception as error:
                print(f"Local MPNet load failed: {type(error).__name__}: {error}")
                print("Falling back to normal model loading...")

        self.model = SentenceTransformer(self.model_name)

    def _load(self) -> None:
        print("=" * 80)
        print("Loading MPNet Embedding Search Service...")
        print(f"Project root: {self.project_root}")
        print(f"Index directory: {self.index_dir}")
        print(f"Database: {self.db_path}")

        self._validate_files()

        print("Loading MPNet metadata...")
        self._load_metadata()

        print(f"Loading MPNet model: {self.model_name}")
        self._load_model()

        print("Loading MPNet FAISS index...")
        self.index = faiss.read_index(str(self.faiss_index_path))

        print("Loading MPNet doc_ids...")
        self.doc_ids = joblib.load(self.doc_ids_path)

        if self.index.ntotal != len(self.doc_ids):
            raise RuntimeError(
                f"FAISS/doc_ids mismatch: FAISS has {self.index.ntotal}, "
                f"doc_ids has {len(self.doc_ids)}"
            )

        print("MPNet Embedding Search Service loaded successfully.")
        print(f"FAISS vectors: {self.index.ntotal}")
        print(f"Doc IDs: {len(self.doc_ids)}")
        print("=" * 80)

    def _encode_query(self, query: str) -> np.ndarray:
        query = (query or "").strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        return query_embedding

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

    def _normalize_text_for_dedup(self, text: str) -> str:
        """
        Normalize raw_text to detect duplicate questions.
        This does not change the displayed raw_text.
        """
        text = text or ""
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)
        return text

    def search(
        self,
        query: str,
        top_k: int = 10,
        fetch_raw_text: bool = True,
        remove_duplicate_texts: bool = False,
        candidate_pool_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search documents using MPNet semantic embeddings.

        Important behavior:
        - By default, duplicate raw_text results are NOT removed.
        - Duplicate raw_text results are marked using:
          is_duplicate_text, duplicate_of_rank, duplicate_of_doc_id.
        - This preserves ranking correctness and official qrels evaluation correctness.

        Parameters:
        - top_k: final number of results.
        - fetch_raw_text: fetch original raw_text from SQLite.
        - remove_duplicate_texts: remove repeated identical raw_text only if explicitly True.
        - candidate_pool_size: retrieve more candidates first, useful only when removing duplicates.
        """
        query = (query or "").strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        top_k = int(top_k)
        top_k = max(1, min(top_k, len(self.doc_ids)))

        if candidate_pool_size is None:
            if remove_duplicate_texts:
                candidate_pool_size = min(len(self.doc_ids), max(top_k * 5, top_k))
            else:
                candidate_pool_size = top_k

        candidate_pool_size = int(candidate_pool_size)
        candidate_pool_size = max(top_k, min(candidate_pool_size, len(self.doc_ids)))

        query_embedding = self._encode_query(query)

        scores, indices = self.index.search(query_embedding, candidate_pool_size)

        scores = scores[0]
        indices = indices[0]

        candidate_doc_ids = [
            str(self.doc_ids[idx])
            for idx in indices
            if idx != -1
        ]

        raw_text_map = {}

        # We need raw_text when displaying results, removing duplicates,
        # or marking duplicates. If fetch_raw_text=False and remove_duplicate_texts=False,
        # this remains lightweight for evaluation and hybrid fusion.
        if fetch_raw_text or remove_duplicate_texts:
            raw_text_map = self._fetch_raw_texts(candidate_doc_ids)

        results: List[Dict[str, Any]] = []
        seen_texts: Dict[str, Dict[str, Any]] = {}

        for original_rank, (score, idx) in enumerate(zip(scores, indices), start=1):
            if idx == -1:
                continue

            doc_id = str(self.doc_ids[idx])
            raw_text = raw_text_map.get(doc_id, "")

            normalized_text = self._normalize_text_for_dedup(raw_text)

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
                        "rank": len(results) + 1,
                        "doc_id": doc_id,
                    }

            # Only remove duplicates when explicitly requested.
            # Default behavior keeps duplicates and marks them.
            if remove_duplicate_texts and is_duplicate_text:
                continue

            final_rank = len(results) + 1

            results.append(
                {
                    "rank": final_rank,
                    "original_rank": original_rank,
                    "doc_id": doc_id,
                    "score": float(score),
                    "mpnet_score": float(score),
                    "mpnet_rank": original_rank,
                    "raw_text": raw_text if fetch_raw_text else "",
                    "model": "MPNet-FAISS",
                    "retrieval_type": "semantic_embedding",
                    "embedding_model": self.model_name,
                    "query": query,
                    "is_duplicate_text": is_duplicate_text,
                    "duplicate_of_rank": duplicate_of_rank,
                    "duplicate_of_doc_id": duplicate_of_doc_id,
                }
            )

            if len(results) >= top_k:
                break

        return results

    def search_for_display(
        self,
        query: str,
        top_k: int = 10,
        candidate_pool_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for UI/demo display.
        Keeps duplicate raw_text results to preserve ranking correctness,
        but marks duplicates using is_duplicate_text metadata.
        """
        return self.search(
            query=query,
            top_k=top_k,
            fetch_raw_text=True,
            remove_duplicate_texts=False,
            candidate_pool_size=candidate_pool_size or top_k,
        )

    def search_doc_ids_only(
        self,
        query: str,
        top_k: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Lightweight search for hybrid fusion and official qrels evaluation.
        Does not fetch raw_text from DB and does not remove duplicates.
        """
        return self.search(
            query=query,
            top_k=top_k,
            fetch_raw_text=False,
            remove_duplicate_texts=False,
            candidate_pool_size=top_k,
        )

    def warmup(self) -> Dict[str, Any]:
        """
        Warm up the model and FAISS index using a small query.
        """
        test_query = "story of kohinoor diamond"
        results = self.search(test_query, top_k=1, fetch_raw_text=False)

        return {
            "status": "ok",
            "message": "MPNet service warmed up successfully.",
            "test_query": test_query,
            "results_count": len(results),
        }

    def get_service_info(self) -> Dict[str, Any]:
        return {
            "service": "MPNetEmbeddingSearchService",
            "model_name": self.model_name,
            "index_dir": str(self.index_dir),
            "db_path": str(self.db_path),
            "faiss_vectors": int(self.index.ntotal) if self.index else 0,
            "doc_ids_count": len(self.doc_ids),
            "metadata": self.metadata,
        }


if __name__ == "__main__":
    service = MPNetEmbeddingSearchService()

    test_query = "what is the stock market"
    results = service.search_for_display(
        query=test_query,
        top_k=5,
    )

    print(f"Query: {test_query}")
    print("=" * 80)

    for result in results:
        print(f"Rank: {result['rank']}")
        print(f"Original Rank: {result['original_rank']}")
        print(f"Doc ID: {result['doc_id']}")
        print(f"Score: {result['score']:.6f}")
        print(f"Raw Text: {result['raw_text']}")

        if result.get("is_duplicate_text"):
            print(
                f"Duplicate Text: Yes | duplicate of rank "
                f"{result.get('duplicate_of_rank')} | doc_id "
                f"{result.get('duplicate_of_doc_id')}"
            )
        else:
            print("Duplicate Text: No")

        print("-" * 80)
