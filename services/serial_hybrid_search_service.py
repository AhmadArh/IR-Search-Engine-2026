
import json
import sqlite3
from pathlib import Path
from collections import defaultdict

import numpy as np
import joblib
from sentence_transformers import SentenceTransformer

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService


class SerialHybridSearchService:
    """
    Serial Hybrid Search Service.

    Serial Hybrid means:
    1. First-stage retrieval generates a candidate set using lexical models.
       Examples: TF-IDF, BM25, or both.
    2. Second-stage retrieval re-ranks only those candidates using Embedding similarity.

    Supported modes:
    - candidate_source="tfidf": TF-IDF candidates -> Embedding reranking
    - candidate_source="bm25": BM25 candidates -> Embedding reranking
    - candidate_source="union": TF-IDF + BM25 candidates -> Embedding reranking
    """

    def __init__(
        self,
        db_path="data/ir_project.db",
        embedding_dir="models/embeddings",
        candidate_pool_size=500,
        max_candidates_for_rerank=1000
    ):
        self.db_path = Path(db_path)
        self.embedding_dir = Path(embedding_dir)

        self.faiss_index_path = self.embedding_dir / "faiss.index"
        self.embedding_file_path = self.embedding_dir / "document_embeddings.dat"
        self.embedding_doc_ids_path = self.embedding_dir / "embedding_doc_ids.joblib"
        self.embedding_metadata_path = self.embedding_dir / "metadata.json"

        self.candidate_pool_size = candidate_pool_size
        self.max_candidates_for_rerank = max_candidates_for_rerank

        print("Loading TF-IDF service...")
        self.tfidf_service = TfidfSearchService()

        print("\nLoading BM25 service...")
        self.bm25_service = BM25SearchService()

        print("\nLoading embedding metadata...")
        with open(self.embedding_metadata_path, "r", encoding="utf-8") as f:
            self.embedding_metadata = json.load(f)

        self.embedding_model_name = self.embedding_metadata["embedding_model"]

        self.embedding_dimension = (
            self.embedding_metadata.get("embedding_dimension")
            or self.embedding_metadata.get("dimension")
            or 384
        )

        print("Embedding model:", self.embedding_model_name)
        print("Embedding dimension:", self.embedding_dimension)

        print("\nLoading embedding model...")
        local_model_path = Path("models/minilm_model")

        if local_model_path.exists():
            print("Loading MiniLM model from local cache...")
            self.embedding_model = SentenceTransformer(
                str(local_model_path)
            )
        else:
            print("Loading MiniLM model from HuggingFace...")
            self.embedding_model = SentenceTransformer(
                self.embedding_model_name
            )

        print("\nLoading embedding doc_ids...")
        self.embedding_doc_ids = joblib.load(self.embedding_doc_ids_path)
        self.embedding_doc_ids = [str(doc_id) for doc_id in self.embedding_doc_ids]

        self.doc_id_to_embedding_index = {
            str(doc_id): index
            for index, doc_id in enumerate(self.embedding_doc_ids)
        }

        print("Embedding doc_ids:", len(self.embedding_doc_ids))

        print("\nLoading document embeddings memmap...")
        self.document_embeddings = np.memmap(
            self.embedding_file_path,
            dtype="float32",
            mode="r",
            shape=(len(self.embedding_doc_ids), self.embedding_dimension)
        )

        print("Serial Hybrid Search Service loaded successfully.")

    def get_tfidf_candidates(self, query, top_k):
        processed_query = self.tfidf_service.preprocessor.preprocess(query)

        if not processed_query.strip():
            return []

        query_vector = self.tfidf_service.vectorizer.transform([processed_query])

        scores = (self.tfidf_service.tfidf_matrix @ query_vector.T).toarray().ravel()

        if scores.size == 0 or np.max(scores) <= 0:
            return []

        top_k = min(top_k, len(scores))

        candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
        candidate_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ]

        candidates = []

        for rank, index in enumerate(candidate_indices, start=1):
            if scores[index] <= 0:
                continue

            candidates.append({
                "doc_id": str(self.tfidf_service.doc_ids[index]),
                "source": "TF-IDF",
                "lexical_rank": rank,
                "lexical_score": float(scores[index])
            })

        return candidates

    def get_bm25_candidates(self, query, top_k):
        query_tokens = self.bm25_service.preprocessor.preprocess_tokens(query)

        if not query_tokens:
            return []

        scores = self.bm25_service.bm25.get_scores(query_tokens)

        if scores.size == 0 or np.max(scores) <= 0:
            return []

        top_k = min(top_k, len(scores))

        candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
        candidate_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ]

        candidates = []

        for rank, index in enumerate(candidate_indices, start=1):
            if scores[index] <= 0:
                continue

            candidates.append({
                "doc_id": str(self.bm25_service.doc_ids[index]),
                "source": "BM25",
                "lexical_rank": rank,
                "lexical_score": float(scores[index])
            })

        return candidates

    def build_candidate_set(self, query, candidate_source):
        candidate_source = candidate_source.lower().strip()

        if candidate_source not in {"tfidf", "bm25", "union"}:
            raise ValueError(
                "candidate_source must be one of: tfidf, bm25, union"
            )

        candidate_info = defaultdict(lambda: {
            "doc_id": None,
            "tfidf_rank": None,
            "bm25_rank": None,
            "tfidf_score": None,
            "bm25_score": None,
            "lexical_rrf_score": 0.0
        })

        if candidate_source in {"tfidf", "union"}:
            tfidf_candidates = self.get_tfidf_candidates(
                query=query,
                top_k=self.candidate_pool_size
            )

            for candidate in tfidf_candidates:
                doc_id = candidate["doc_id"]

                candidate_info[doc_id]["doc_id"] = doc_id
                candidate_info[doc_id]["tfidf_rank"] = candidate["lexical_rank"]
                candidate_info[doc_id]["tfidf_score"] = candidate["lexical_score"]
                candidate_info[doc_id]["lexical_rrf_score"] += 1.0 / (
                    60 + candidate["lexical_rank"]
                )

        if candidate_source in {"bm25", "union"}:
            bm25_candidates = self.get_bm25_candidates(
                query=query,
                top_k=self.candidate_pool_size
            )

            for candidate in bm25_candidates:
                doc_id = candidate["doc_id"]

                candidate_info[doc_id]["doc_id"] = doc_id
                candidate_info[doc_id]["bm25_rank"] = candidate["lexical_rank"]
                candidate_info[doc_id]["bm25_score"] = candidate["lexical_score"]
                candidate_info[doc_id]["lexical_rrf_score"] += 1.0 / (
                    60 + candidate["lexical_rank"]
                )

        candidates = list(candidate_info.values())

        candidates = [
            candidate for candidate in candidates
            if candidate["doc_id"] in self.doc_id_to_embedding_index
        ]

        candidates = sorted(
            candidates,
            key=lambda item: (-item["lexical_rrf_score"], item["doc_id"])
        )

        return candidates[:self.max_candidates_for_rerank]

    def rerank_candidates_with_embedding(self, query, candidates):
        if not candidates:
            return []

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype("float32")[0]

        candidate_doc_ids = [
            candidate["doc_id"]
            for candidate in candidates
        ]

        candidate_embedding_indices = [
            self.doc_id_to_embedding_index[doc_id]
            for doc_id in candidate_doc_ids
        ]

        candidate_embeddings = self.document_embeddings[candidate_embedding_indices]

        semantic_scores = candidate_embeddings @ query_embedding

        reranked_results = []

        for candidate, semantic_score in zip(candidates, semantic_scores):
            reranked_results.append({
                **candidate,
                "semantic_score": float(semantic_score)
            })

        reranked_results = sorted(
            reranked_results,
            key=lambda item: (
                -item["semantic_score"],
                -item["lexical_rrf_score"],
                item["doc_id"]
            )
        )

        return reranked_results

    def fetch_raw_texts(self, doc_ids):
        if not doc_ids:
            return {}

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        placeholders = ",".join(["?"] * len(doc_ids))

        cursor.execute(
            f"""
            SELECT doc_id, raw_text
            FROM documents
            WHERE doc_id IN ({placeholders})
            """,
            [str(doc_id) for doc_id in doc_ids]
        )

        rows = cursor.fetchall()
        conn.close()

        return {
            str(doc_id): raw_text
            for doc_id, raw_text in rows
        }

    def search(
        self,
        query,
        top_k=10,
        candidate_source="union"
    ):
        candidates = self.build_candidate_set(
            query=query,
            candidate_source=candidate_source
        )

        reranked_results = self.rerank_candidates_with_embedding(
            query=query,
            candidates=candidates
        )

        top_results = reranked_results[:top_k]

        raw_text_by_doc_id = self.fetch_raw_texts(
            [result["doc_id"] for result in top_results]
        )

        final_results = []

        for rank, result in enumerate(top_results, start=1):
            doc_id = result["doc_id"]

            final_results.append({
                "rank": rank,
                "doc_id": doc_id,
                "candidate_source": candidate_source,
                "semantic_score": result["semantic_score"],
                "lexical_rrf_score": result["lexical_rrf_score"],
                "tfidf_rank": result["tfidf_rank"],
                "bm25_rank": result["bm25_rank"],
                "tfidf_score": result["tfidf_score"],
                "bm25_score": result["bm25_score"],
                "raw_text": raw_text_by_doc_id.get(
                    doc_id,
                    "[RAW TEXT NOT FOUND]"
                )
            })

        return final_results

