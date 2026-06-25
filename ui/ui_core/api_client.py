import requests


API_BASE_URL = "http://127.0.0.1:8000"


def api_health_check():
    response = requests.get(f"{API_BASE_URL}/health", timeout=10)
    response.raise_for_status()
    return response.json()


def api_search(
    query,
    model_choice,
    dataset_choice="beir/quora/test",
    top_k=10,
    use_query_refinement=False,
    rrf_k=60,
    candidate_pool_size=100,
    serial_candidate_source="union",
    bm25_k1=1.5,
    bm25_b=0.75,
    **ignored_hybrid_weights,
):
    """
    REST API search client.

    Hybrid fusion weights are intentionally ignored here so that REST API remains
    compatible with the older api/main.py version.
    The weights can still work in Direct Python Service Calls from the UI.
    """

    payload = {
        "query": str(query),
        "model_choice": str(model_choice),
        "dataset_choice": str(dataset_choice),
        "top_k": int(top_k),
        "use_query_refinement": bool(use_query_refinement),
        "rrf_k": int(rrf_k),
        "candidate_pool_size": int(candidate_pool_size),
        "serial_candidate_source": str(serial_candidate_source),
        "bm25_k1": float(bm25_k1),
        "bm25_b": float(bm25_b),
    }

    response = requests.post(
        f"{API_BASE_URL}/search",
        json=payload,
        timeout=300,
    )

    response.raise_for_status()
    return response.json()


def api_suggest(prefix, max_suggestions=10):
    payload = {
        "prefix": str(prefix),
        "max_suggestions": int(max_suggestions),
    }

    response = requests.post(
        f"{API_BASE_URL}/suggestions",
        json=payload,
        timeout=30,
    )

    response.raise_for_status()
    return response.json()
