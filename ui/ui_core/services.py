from functools import lru_cache

from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService
from services.embedding_search_service import EmbeddingSearchService
from services.hybrid_search_service import HybridSearchService
from services.hybrid_three_model_search_service import HybridThreeModelSearchService
from services.serial_hybrid_search_service import SerialHybridSearchService
from services.query_refinement_service import QueryRefinementService

# New services
from services.mpnet_embedding_search_service import MPNetEmbeddingSearchService
from services.dual_embedding_hybrid_search_service import DualEmbeddingHybridSearchService
from services.four_model_hybrid_search_service import FourModelHybridSearchService


@lru_cache(maxsize=1)
def get_tfidf_service():
    print("Loading TF-IDF service...")
    return TfidfSearchService()


@lru_cache(maxsize=1)
def get_bm25_service():
    print("Loading BM25 service...")
    return BM25SearchService()


@lru_cache(maxsize=1)
def get_embedding_service():
    print("Loading Embedding-FAISS service...")
    return EmbeddingSearchService()


@lru_cache(maxsize=1)
def get_mpnet_embedding_service():
    print("Loading MPNet-FAISS service...")
    return MPNetEmbeddingSearchService()


@lru_cache(maxsize=1)
def get_hybrid_rrf_2_service():
    print("Loading Parallel Hybrid-RRF-2 service...")
    return HybridSearchService()


@lru_cache(maxsize=1)
def get_hybrid_rrf_3_service():
    print("Loading Parallel Hybrid-RRF-3 service...")
    return HybridThreeModelSearchService()


@lru_cache(maxsize=1)
def get_serial_hybrid_service():
    print("Loading Serial Hybrid service...")
    return SerialHybridSearchService(
        candidate_pool_size=500,
        max_candidates_for_rerank=1000
    )


@lru_cache(maxsize=1)
def get_dual_embedding_hybrid_service():
    print("Loading Dual-Embedding-Hybrid-RRF service...")
    return DualEmbeddingHybridSearchService()


@lru_cache(maxsize=1)
def get_four_model_hybrid_service():
    print("Loading Four-Model-Hybrid-RRF service...")
    return FourModelHybridSearchService()


@lru_cache(maxsize=1)
def get_query_refinement_service():
    print("Loading Query Refinement service...")
    return QueryRefinementService(
        use_wordnet=False,
        enable_spelling_correction=True
    )


@lru_cache(maxsize=1)
def get_search_suggestion_service():
    print("Loading Search Suggestion service...")

    # Lazy import:
    # This prevents Search Suggestion errors from breaking the whole project startup.
    from services.search_suggestion_service import SearchSuggestionService

    return SearchSuggestionService()


def get_search_suggestions(prefix, max_suggestions=10):
    prefix = str(prefix or "").strip()

    if not prefix:
        return []

    service = get_search_suggestion_service()

    return service.suggest(
        prefix=prefix,
        max_suggestions=int(max_suggestions)
    )



@lru_cache(maxsize=1)
def get_topic_detection_service():
    print("Loading Topic Detection service...")

    # Lazy import:
    # Topic Detection is an extra analysis feature.
    # It is loaded only when the user enables it from the UI.
    # It does not affect search startup, ranking, scores, or retrieved documents.
    from services.topic_detection_service import TopicDetectionService

    return TopicDetectionService()


def run_topic_detection_on_results(
    results,
    use_topic_detection=False,
    n_topics=3,
    top_words=8,
    feature_context=None
):
    """
    Run Topic Detection after search results are already produced.

    Important:
    - This feature is analysis-only.
    - It does not change ranking.
    - It does not change scores.
    - It does not add, remove, or filter retrieved documents.
    - It only reads the retrieved results and returns topic analysis + chart path.
    """

    if not use_topic_detection:
        return (
            "### Topic Detection on Retrieved Results\n"
            "- Status: `OFF`\n"
            "- Role: `Analysis only; it does not modify ranking or scores.`",
            None
        )

    service = get_topic_detection_service()

    return service.detect_topics(
        results=results,
        n_topics=int(n_topics),
        top_words=int(top_words),
        feature_context=feature_context
    )


def refine_query_if_enabled(query, use_query_refinement):
    if not use_query_refinement:
        markdown = (
            "### Query Processing\n"
            f"- Original query: `{query}`\n"
            f"- Query used for search: `{query}`\n"
            "- Query refinement: `OFF`"
        )
        return query, markdown

    refinement_service = get_query_refinement_service()
    refinement_output = refinement_service.refine(query)

    original_query = refinement_output.get("original_query", query)
    normalized_query = refinement_output.get("normalized_query", "")
    corrected_query = refinement_output.get("corrected_query", "")
    refined_query = refinement_output.get("refined_query", "")
    spelling_corrections = refinement_output.get("spelling_corrections", {})

    final_query = refined_query or corrected_query or normalized_query or query

    markdown = (
        "### Query Refinement Output\n"
        f"- Original query: `{original_query}`\n"
        f"- Corrected query: `{corrected_query}`\n"
        f"- Refined query used for search: `{final_query}`\n"
        f"- Spelling corrections: `{spelling_corrections}`"
    )

    return final_query, markdown


def run_model_search(
    model_choice,
    query,
    top_k,
    rrf_k,
    candidate_pool_size,
    serial_candidate_source,
    bm25_k1,
    bm25_b,
    tfidf_weight=0.5,
    bm25_weight=0.7,
    embedding_weight=2.0,
    minilm_weight=1.0,
    mpnet_weight=1.0
):
    # Convert UI slider values to floats.
    # Defaults are evaluation-based and can be changed from the interface.
    tfidf_weight = float(tfidf_weight)
    bm25_weight = float(bm25_weight)
    embedding_weight = float(embedding_weight)
    minilm_weight = float(minilm_weight)
    mpnet_weight = float(mpnet_weight)

    if model_choice == "TF-IDF":
        return get_tfidf_service().search(query=query, top_k=top_k)

    if model_choice == "BM25":
        service = get_bm25_service()
        try:
            service.bm25.k1 = bm25_k1
            service.bm25.b = bm25_b
        except Exception:
            pass
        return service.search(query=query, top_k=top_k)

    if model_choice == "Embedding-FAISS":
        return get_embedding_service().search(query=query, top_k=top_k)

    if model_choice == "MPNet-FAISS":
        return get_mpnet_embedding_service().search(
            query=query,
            top_k=top_k,
            fetch_raw_text=True,
            remove_duplicate_texts=False,
            candidate_pool_size=top_k,
        )

    if model_choice == "Parallel Hybrid-RRF-2 (TF-IDF + BM25)":
        service = get_hybrid_rrf_2_service()
        try:
            return service.search(
                query=query,
                top_k=top_k,
                candidate_pool_size=candidate_pool_size,
                rrf_k=rrf_k,
                tfidf_weight=tfidf_weight,
                bm25_weight=bm25_weight
            )
        except TypeError:
            return service.search(query=query, top_k=top_k)

    if model_choice == "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)":
        service = get_hybrid_rrf_3_service()
        try:
            return service.search(
                query=query,
                top_k=top_k,
                candidate_pool_size=candidate_pool_size,
                rrf_k=rrf_k,
                tfidf_weight=tfidf_weight,
                bm25_weight=bm25_weight,
                embedding_weight=embedding_weight
            )
        except TypeError:
            return service.search(query=query, top_k=top_k)

    if model_choice == "Serial Hybrid":
        service = get_serial_hybrid_service()
        try:
            return service.search(
                query=query,
                top_k=top_k,
                candidate_source=serial_candidate_source
            )
        except TypeError:
            return service.search(query=query, top_k=top_k)

    if model_choice == "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)":
        service = get_dual_embedding_hybrid_service()
        return service.search(
            query=query,
            top_k=top_k,
            candidate_pool_size=candidate_pool_size,
            rrf_k=rrf_k,
            minilm_weight=minilm_weight,
            mpnet_weight=mpnet_weight,
            fetch_raw_text=True,
        )

    if model_choice == "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)":
        service = get_four_model_hybrid_service()
        return service.search(
            query=query,
            top_k=top_k,
            candidate_pool_size=candidate_pool_size,
            rrf_k=rrf_k,
            # Default values are evaluation-based, but the UI can override them.
            tfidf_weight=tfidf_weight,
            bm25_weight=bm25_weight,
            minilm_weight=minilm_weight,
            mpnet_weight=mpnet_weight,
            fetch_raw_text=True,
        )

    raise ValueError(f"Unknown model choice: {model_choice}")


def warm_up_model_service(model_choice):
    """
    Load one selected retrieval service into memory.

    This does not train models and does not rebuild indexes.
    It only loads already saved files from models/ and caches them using lru_cache.
    """

    model_choice = str(model_choice)

    if model_choice == "TF-IDF":
        get_tfidf_service()
        return "TF-IDF service loaded and cached."

    if model_choice == "BM25":
        get_bm25_service()
        return "BM25 service loaded and cached."

    if model_choice == "Embedding-FAISS":
        get_embedding_service()
        return "Embedding-FAISS service loaded and cached."

    if model_choice == "MPNet-FAISS":
        get_mpnet_embedding_service()
        return "MPNet-FAISS service loaded and cached."

    if model_choice == "Parallel Hybrid-RRF-2 (TF-IDF + BM25)":
        get_hybrid_rrf_2_service()
        return "Parallel Hybrid-RRF-2 service loaded and cached."

    if model_choice == "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)":
        get_hybrid_rrf_3_service()
        return "Parallel Hybrid-RRF-3 service loaded and cached."

    if model_choice == "Serial Hybrid":
        get_serial_hybrid_service()
        return "Serial Hybrid service loaded and cached."

    if model_choice == "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)":
        get_dual_embedding_hybrid_service()
        return "Dual-Embedding-Hybrid-RRF service loaded and cached."

    if model_choice == "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)":
        get_four_model_hybrid_service()
        return "Four-Model-Hybrid-RRF service loaded and cached."

    return f"No warm-up rule found for model: {model_choice}"


def warm_up_startup_models():
    """
    Load important models automatically when the UI starts.

    Recommended for 16GB RAM:
    - TF-IDF
    - BM25
    - Parallel Hybrid-RRF-2

    Embedding models can be added later if the laptop handles memory well.
    """

    models_to_warm_up = [
        "TF-IDF",
        "BM25",
        "Parallel Hybrid-RRF-2 (TF-IDF + BM25)",
        "Embedding-FAISS",

        # Uncomment later only if you want them to load with the UI:
        # "MPNet-FAISS",
        # "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)",
        # "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)",
        # "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)",

        # "MPNet-FAISS",
        # "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)",
        # "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)",
        # "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)",
    ]

    messages = []

    for model_choice in models_to_warm_up:
        try:
            message = warm_up_model_service(model_choice)
            messages.append(f"✅ {message}")
        except Exception as error:
            messages.append(
                f"⚠️ Failed to warm up {model_choice}: "
                f"{type(error).__name__}: {error}"
            )

    return "\n".join(messages)
