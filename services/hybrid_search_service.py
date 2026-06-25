
from collections import defaultdict

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService


class HybridSearchService:
    def __init__(
        self,
        rrf_k: int = 60,
        candidate_pool_size: int = 100
    ):
        self.rrf_k = rrf_k
        self.candidate_pool_size = candidate_pool_size

        print("Loading TF-IDF service for Hybrid Search...")
        self.tfidf_service = TfidfSearchService()

        print("\nLoading BM25 service for Hybrid Search...")
        self.bm25_service = BM25SearchService()

        print("\nHybrid Search Service loaded successfully.")
        print("RRF k:", self.rrf_k)
        print("Candidate pool size:", self.candidate_pool_size)

    def reciprocal_rank_fusion(self, ranked_lists, weights=None, rrf_k=None):
        """
        RRF formula:
        score(doc) = sum( weight / (rrf_k + rank) )

        We use ranks, not raw TF-IDF/BM25 scores.
        """

        effective_rrf_k = int(rrf_k) if rrf_k is not None else int(self.rrf_k)

        if weights is None:
            weights = [1.0 for _ in ranked_lists]

        rrf_scores = defaultdict(float)
        source_ranks = defaultdict(dict)

        for list_index, ranked_doc_ids in enumerate(ranked_lists):
            weight = float(weights[list_index])
            source_name = "tfidf" if list_index == 0 else "bm25"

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
        bm25_weight: float = 1.0
    ):
        effective_candidate_pool_size = (
            int(candidate_pool_size)
            if candidate_pool_size is not None
            else int(self.candidate_pool_size)
        )

        effective_rrf_k = (
            int(rrf_k)
            if rrf_k is not None
            else int(self.rrf_k)
        )

        tfidf_response = self.tfidf_service.search(
            query=query,
            top_k=effective_candidate_pool_size
        )

        bm25_response = self.bm25_service.search(
            query=query,
            top_k=effective_candidate_pool_size
        )

        tfidf_results = tfidf_response["results"]
        bm25_results = bm25_response["results"]

        tfidf_ranked_doc_ids = [
            result["doc_id"]
            for result in tfidf_results
        ]

        bm25_ranked_doc_ids = [
            result["doc_id"]
            for result in bm25_results
        ]

        fused_doc_ids, rrf_scores, source_ranks = self.reciprocal_rank_fusion(
            ranked_lists=[
                tfidf_ranked_doc_ids,
                bm25_ranked_doc_ids
            ],
            weights=[
                tfidf_weight,
                bm25_weight
            ],
            rrf_k=effective_rrf_k
        )

        final_doc_ids = fused_doc_ids[:top_k]

        raw_documents = self.tfidf_service.fetch_raw_documents(final_doc_ids)

        results = []

        for rank, doc_id in enumerate(final_doc_ids, start=1):
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "rrf_score": rrf_scores[doc_id],
                "tfidf_rank": source_ranks[doc_id].get("tfidf"),
                "bm25_rank": source_ranks[doc_id].get("bm25"),
                "raw_text": raw_documents.get(doc_id, "")
            })

        return {
            "query": query,
            "processed_query": tfidf_response["processed_query"],
            "method": "Parallel Hybrid Search using RRF",
            "rrf_k": effective_rrf_k,
            "candidate_pool_size": effective_candidate_pool_size,
            "weights": {
                "tfidf_weight": tfidf_weight,
                "bm25_weight": bm25_weight
            },
            "results": results
        }

