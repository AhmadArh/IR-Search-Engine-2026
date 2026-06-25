from collections import defaultdict

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService
from services.embedding_search_service import EmbeddingSearchService


class HybridThreeModelSearchService:
    def __init__(
        self,
        rrf_k: int = 60,
        candidate_pool_size: int = 100
    ):
        """
        Hybrid Search using:
        1. TF-IDF
        2. BM25
        3. Embedding-FAISS

        Fusion method:
        Weighted Reciprocal Rank Fusion (Weighted RRF)

        This service does not modify any existing model/index.
        It only reads results from existing services and fuses their ranks.
        """

        self.rrf_k = int(rrf_k)
        self.candidate_pool_size = int(candidate_pool_size)

        print("Loading TF-IDF service...")
        self.tfidf_service = TfidfSearchService()

        print("\nLoading BM25 service...")
        self.bm25_service = BM25SearchService()

        print("\nLoading Embedding Search service...")
        self.embedding_service = EmbeddingSearchService()

        print("\nHybrid Three-Model Search Service loaded successfully.")
        print("Default RRF k:", self.rrf_k)
        print("Default candidate pool size:", self.candidate_pool_size)

    def reciprocal_rank_fusion(self, ranked_lists, weights=None, rrf_k=None):
        """
        Weighted RRF formula:

        score(doc) = sum(weight / (rrf_k + rank))

        We use ranks, not raw scores, because TF-IDF, BM25,
        and Embedding scores are not on the same scale.
        """

        effective_rrf_k = int(rrf_k) if rrf_k is not None else self.rrf_k

        if weights is None:
            weights = [1.0 for _ in ranked_lists]

        weights = [float(weight) for weight in weights]

        rrf_scores = defaultdict(float)
        source_ranks = defaultdict(dict)

        source_names = [
            "tfidf",
            "bm25",
            "embedding"
        ]

        for list_index, ranked_doc_ids in enumerate(ranked_lists):
            source_name = source_names[list_index]
            weight = weights[list_index]

            # A weight of 0 disables the influence of this source.
            if weight == 0:
                continue

            for rank, doc_id in enumerate(ranked_doc_ids, start=1):
                rrf_scores[doc_id] += weight / (effective_rrf_k + rank)
                source_ranks[doc_id][source_name] = rank

        fused_doc_ids = sorted(
            rrf_scores.keys(),
            key=lambda doc_id: (-rrf_scores[doc_id], doc_id)
        )

        return fused_doc_ids, rrf_scores, source_ranks

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_pool_size: int = None,
        rrf_k: int = None,
        tfidf_weight: float = 1.0,
        bm25_weight: float = 1.0,
        embedding_weight: float = 1.0
    ):
        """
        Executes weighted three-model hybrid search.

        The important point:
        candidate_pool_size, rrf_k, and fusion weights can be passed from the UI/API.
        They are not static values inside the service.
        """

        effective_candidate_pool_size = (
            int(candidate_pool_size)
            if candidate_pool_size is not None
            else self.candidate_pool_size
        )

        effective_rrf_k = (
            int(rrf_k)
            if rrf_k is not None
            else self.rrf_k
        )

        tfidf_weight = float(tfidf_weight)
        bm25_weight = float(bm25_weight)
        embedding_weight = float(embedding_weight)

        tfidf_response = self.tfidf_service.search(
            query=query,
            top_k=effective_candidate_pool_size
        )

        bm25_response = self.bm25_service.search(
            query=query,
            top_k=effective_candidate_pool_size
        )

        embedding_response = self.embedding_service.search(
            query=query,
            top_k=effective_candidate_pool_size
        )

        tfidf_results = tfidf_response["results"]
        bm25_results = bm25_response["results"]
        embedding_results = embedding_response["results"]

        tfidf_ranked_doc_ids = [
            result["doc_id"]
            for result in tfidf_results
        ]

        bm25_ranked_doc_ids = [
            result["doc_id"]
            for result in bm25_results
        ]

        embedding_ranked_doc_ids = [
            result["doc_id"]
            for result in embedding_results
        ]

        fused_doc_ids, rrf_scores, source_ranks = self.reciprocal_rank_fusion(
            ranked_lists=[
                tfidf_ranked_doc_ids,
                bm25_ranked_doc_ids,
                embedding_ranked_doc_ids
            ],
            weights=[
                tfidf_weight,
                bm25_weight,
                embedding_weight
            ],
            rrf_k=effective_rrf_k
        )

        final_doc_ids = fused_doc_ids[:top_k]

        # We use TF-IDF service only to fetch raw_text from the database,
        # because all services read from the same documents table.
        raw_documents = self.tfidf_service.fetch_raw_documents(final_doc_ids)

        results = []

        for rank, doc_id in enumerate(final_doc_ids, start=1):
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "rrf_score": rrf_scores[doc_id],
                "tfidf_rank": source_ranks[doc_id].get("tfidf"),
                "bm25_rank": source_ranks[doc_id].get("bm25"),
                "embedding_rank": source_ranks[doc_id].get("embedding"),
                "raw_text": raw_documents.get(doc_id, "")
            })

        return {
            "query": query,
            "method": "Three-Model Hybrid Search using Weighted RRF",
            "models": [
                "TF-IDF",
                "BM25",
                "Embedding-FAISS"
            ],
            "rrf_k": effective_rrf_k,
            "candidate_pool_size": effective_candidate_pool_size,
            "weights": {
                "tfidf_weight": tfidf_weight,
                "bm25_weight": bm25_weight,
                "embedding_weight": embedding_weight
            },
            "results": results
        }
