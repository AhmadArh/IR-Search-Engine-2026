import os
import time
from pathlib import Path
import sys
import sqlite3
import json
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

# Force offline mode for Hugging Face / Transformers.
# This must be set before importing services that may load embedding models.
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

DB_PATH = PROJECT_ROOT / "data" / "ir_project.db"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

from ui.ui_core.config import (
    DATASET_OPTIONS,
    BASIC_MODEL_OPTIONS,
    MODEL_OPTIONS,
    SERIAL_SOURCE_OPTIONS,
)

from ui.ui_core.services import (
    refine_query_if_enabled,
    run_model_search,
    get_search_suggestions,
    warm_up_startup_models,
)

from services.session_history_service import SessionHistoryService

try:
    from services.preprocessing_service import PreprocessingService
except Exception:
    PreprocessingService = None


app = FastAPI(
    title="IR Project 2026 REST API Gateway",
    description=(
        "REST API Gateway for the Information Retrieval System. "
        "It exposes preprocessing, query refinement, retrieval, hybrid search, "
        "session history, evaluation, and database access services."
    ),
    version="1.1.0",
)


@app.on_event("startup")
def startup_warm_up():
    """
    Load selected retrieval services when FastAPI starts.

    This does not train models and does not rebuild indexes.
    It only loads already saved files from models/ into memory using lru_cache.
    """
    print("\nStarting FastAPI offline model warm-up...")
    start_time = time.time()

    warmup_report = warm_up_startup_models()
    print(warmup_report)

    elapsed_time = time.time() - start_time
    print(f"FastAPI model warm-up finished in {elapsed_time:.2f} seconds.\n")


session_history_service = SessionHistoryService()


def create_preprocessor():
    if PreprocessingService is None:
        return None

    try:
        return PreprocessingService(use_stemming=False)
    except TypeError:
        return PreprocessingService()
    except Exception:
        return None


preprocessor = create_preprocessor()


def make_json_safe(value: Any) -> Any:
    """
    Convert numpy/pandas/non-standard objects into JSON-safe values.
    """
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}

    if isinstance(value, list):
        return [make_json_safe(v) for v in value]

    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]

    if hasattr(value, "to_dict"):
        try:
            return value.to_dict(orient="records")
        except Exception:
            pass

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    return value


def normalize_search_results(raw_results: Any) -> List[Dict[str, Any]]:
    """
    Normalize search service outputs into a list of result dictionaries.

    Supported outputs:
    - list[dict]
    - {"results": [...]}
    - {"ranked_results": [...]}
    - {"documents": [...]}
    - {"data": [...]}

    Metadata dictionaries without a result list are not treated as ranked results.
    """
    safe_results = make_json_safe(raw_results)

    if isinstance(safe_results, list):
        normalized = []
        for item in safe_results:
            if isinstance(item, dict):
                normalized.append(item)
            else:
                normalized.append({"doc_id": str(item)})
        return normalized

    if isinstance(safe_results, dict):
        for key in ["results", "ranked_results", "documents", "data", "items"]:
            value = safe_results.get(key)
            if isinstance(value, list):
                normalized = []
                for item in value:
                    if isinstance(item, dict):
                        normalized.append(item)
                    else:
                        normalized.append({"doc_id": str(item)})
                return normalized

        # Single result dict only if it really looks like a result.
        if any(key in safe_results for key in ["doc_id", "document_id", "id", "raw_text", "score"]):
            return [safe_results]

        return []

    if isinstance(safe_results, (str, int)):
        return [{"doc_id": str(safe_results)}]

    return []


def get_all_available_models() -> List[str]:
    models = []
    for model in BASIC_MODEL_OPTIONS + MODEL_OPTIONS:
        if model not in models:
            models.append(model)
    return models


def find_model_by_keywords(keywords: List[str], fallback: Optional[str] = None) -> str:
    """
    Find a model from config using keywords to avoid hard-coding fragile names.
    """
    all_models = get_all_available_models()

    if fallback and fallback in all_models:
        return fallback

    for model in all_models:
        lower_model = model.lower()
        if all(keyword.lower() in lower_model for keyword in keywords):
            return model

    raise HTTPException(
        status_code=400,
        detail=f"No configured model matches keywords: {keywords}. Available models: {all_models}",
    )


def fetch_one_from_db(query: str, params: tuple) -> Optional[Dict[str, Any]]:
    if not DB_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(query, params).fetchone()

    if row is None:
        return None

    return dict(row)


def fetch_all_from_db(query: str, params: tuple = ()) -> List[Dict[str, Any]]:
    if not DB_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    return [dict(row) for row in rows]


class TextRequest(BaseModel):
    text: str = Field(..., description="Input text")


class QueryRefinementRequest(BaseModel):
    query: str = Field(..., description="User query")
    use_query_refinement: bool = Field(default=True)


class SearchSuggestionRequest(BaseModel):
    prefix: str = Field(..., description="Current prefix typed by the user")
    max_suggestions: int = Field(default=10, ge=1, le=20)


class SessionHistoryRequest(BaseModel):
    current_query: str
    history_queries: List[str] = Field(default_factory=list)
    mode: str = Field(default="hybrid", description="embedding, lexical, or hybrid")
    update_history: bool = Field(default=True)


class SearchRequest(BaseModel):
    query: str
    model_choice: str = Field(default="Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)")
    dataset_choice: str = Field(default="beir/quora/test")
    top_k: int = Field(default=10, ge=1, le=50)
    use_query_refinement: bool = Field(default=False)

    rrf_k: int = Field(default=60, ge=10, le=200)
    candidate_pool_size: int = Field(default=100, ge=20, le=1000)
    serial_candidate_source: str = Field(default="union")

    bm25_k1: float = Field(default=1.5, ge=0.1, le=5.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)


class SearchResponse(BaseModel):
    status: str
    dataset: str
    model: str
    original_query: str
    final_query: str
    query_refinement_active: bool
    top_k: int
    results_count: int
    results: List[Dict[str, Any]]


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "IR Project 2026 REST API Gateway is running.",
        "interactive_docs": "/docs",
        "health": "/health",
        "models": "/models",
        "evaluation_summaries": "/evaluation/summaries",
    }


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "IR REST API Gateway",
        "database_exists": DB_PATH.exists(),
        "preprocessor_loaded": preprocessor is not None,
        "available_models_count": len(get_all_available_models()),
    }


@app.get("/datasets")
def get_datasets() -> Dict[str, Any]:
    return {
        "datasets": DATASET_OPTIONS,
    }


@app.get("/models")
def get_models() -> Dict[str, Any]:
    all_models = get_all_available_models()

    return {
        "basic_models": BASIC_MODEL_OPTIONS,
        "all_models": all_models,
        "recommended_final_model": "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)",
        "new_models": [
            "MPNet-FAISS",
            "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)",
            "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)",
        ],
    }


@app.post("/preprocess")
def preprocess_text(request: TextRequest) -> Dict[str, Any]:
    if preprocessor is None:
        raise HTTPException(
            status_code=500,
            detail="Preprocessing service could not be loaded.",
        )

    try:
        processed_text = preprocessor.preprocess(request.text)
        return {
            "status": "success",
            "original_text": request.text,
            "processed_text": processed_text,
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {error}",
        )


@app.post("/query-refinement")
def query_refinement(request: QueryRefinementRequest) -> Dict[str, Any]:
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        final_query, markdown_report = refine_query_if_enabled(
            query=query,
            use_query_refinement=request.use_query_refinement,
        )

        return {
            "status": "success",
            "original_query": query,
            "query_refinement_active": request.use_query_refinement,
            "final_query": final_query,
            "report": markdown_report,
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {error}",
        )


@app.post("/suggestions")
def search_suggestions(request: SearchSuggestionRequest) -> Dict[str, Any]:
    prefix = request.prefix.strip()

    if not prefix:
        return {
            "status": "success",
            "prefix": request.prefix,
            "count": 0,
            "suggestions": [],
        }

    try:
        suggestions = get_search_suggestions(
            prefix=prefix,
            max_suggestions=request.max_suggestions,
        )

        return {
            "status": "success",
            "prefix": prefix,
            "count": len(suggestions),
            "suggestions": suggestions,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {error}",
        )


@app.post("/session-history/contextual-query")
def build_session_contextual_query(request: SessionHistoryRequest) -> Dict[str, Any]:
    current_query = request.current_query.strip()

    if not current_query:
        raise HTTPException(status_code=400, detail="Current query cannot be empty.")

    try:
        session_info = session_history_service.build_contextual_query(
            current_query=current_query,
            history_queries=request.history_queries,
            mode=request.mode,
        )

        updated_history = request.history_queries

        if request.update_history:
            try:
                updated_history = session_history_service.update_history(
                    history_queries=request.history_queries,
                    current_query=current_query,
                    reset_history=session_info.get("should_reset_history", False),
                )
            except TypeError:
                updated_history = session_history_service.update_history(
                    history_queries=request.history_queries,
                    current_query=current_query,
                )

        return {
            "status": "success",
            "session_info": make_json_safe(session_info),
            "updated_history": updated_history,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {error}",
        )


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    query = request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if request.dataset_choice not in DATASET_OPTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported dataset: {request.dataset_choice}",
        )

    all_models = get_all_available_models()
    if request.model_choice not in all_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model: {request.model_choice}. Available models: {all_models}",
        )

    if request.serial_candidate_source not in SERIAL_SOURCE_OPTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported serial candidate source: {request.serial_candidate_source}",
        )

    try:
        final_query, _ = refine_query_if_enabled(
            query=query,
            use_query_refinement=request.use_query_refinement,
        )

        results = run_model_search(
            model_choice=request.model_choice,
            query=final_query,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
            candidate_pool_size=request.candidate_pool_size,
            serial_candidate_source=request.serial_candidate_source,
            bm25_k1=request.bm25_k1,
            bm25_b=request.bm25_b,
        )

        safe_results = normalize_search_results(results)

        return SearchResponse(
            status="success",
            dataset=request.dataset_choice,
            model=request.model_choice,
            original_query=query,
            final_query=final_query,
            query_refinement_active=request.use_query_refinement,
            top_k=request.top_k,
            results_count=len(safe_results),
            results=safe_results,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"{type(error).__name__}: {error}",
        )


@app.post("/retrieval/tfidf")
def tfidf_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = find_model_by_keywords(["tf"], fallback="TF-IDF")
    return search(request)


@app.post("/retrieval/bm25")
def bm25_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = find_model_by_keywords(["bm25"], fallback="BM25")
    return search(request)


@app.post("/retrieval/embedding")
def embedding_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = find_model_by_keywords(["embedding"], fallback="Embedding-FAISS")
    return search(request)


@app.post("/retrieval/embedding/minilm")
def minilm_embedding_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = "Embedding-FAISS"
    return search(request)


@app.post("/retrieval/embedding/mpnet")
def mpnet_embedding_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = "MPNet-FAISS"
    return search(request)


@app.post("/retrieval/hybrid/parallel-2")
def parallel_hybrid_2_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = find_model_by_keywords(["hybrid", "2"])
    return search(request)


@app.post("/retrieval/hybrid/parallel-3")
def parallel_hybrid_3_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = find_model_by_keywords(["hybrid", "3"])
    return search(request)


@app.post("/retrieval/hybrid/serial")
def serial_hybrid_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = find_model_by_keywords(["serial"])
    return search(request)


@app.post("/retrieval/hybrid/dual-embedding")
def dual_embedding_hybrid_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)"
    return search(request)


@app.post("/retrieval/hybrid/four-model")
def four_model_hybrid_search(request: SearchRequest) -> SearchResponse:
    request.model_choice = "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)"
    return search(request)


@app.get("/documents/{doc_id}")
def get_document_by_id(doc_id: str) -> Dict[str, Any]:
    row = fetch_one_from_db(
        "SELECT doc_id, raw_text FROM documents WHERE doc_id = ?",
        (doc_id,),
    )

    if row is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")

    return {
        "status": "success",
        "document": row,
    }


@app.get("/qrels/query/{query_id}")
def get_qrels_by_query_id(query_id: str) -> Dict[str, Any]:
    rows = fetch_all_from_db(
        """
        SELECT query_id, doc_id, relevance
        FROM qrels
        WHERE query_id = ?
        ORDER BY relevance DESC, doc_id
        """,
        (query_id,),
    )

    return {
        "status": "success",
        "query_id": query_id,
        "count": len(rows),
        "qrels": rows,
    }


@app.get("/queries/{query_id}")
def get_query_by_id(query_id: str) -> Dict[str, Any]:
    row = fetch_one_from_db(
        "SELECT query_id, text FROM queries WHERE query_id = ?",
        (query_id,),
    )

    if row is None:
        raise HTTPException(status_code=404, detail=f"Query not found: {query_id}")

    return {
        "status": "success",
        "query": row,
    }


@app.get("/evaluation/summaries")
def get_evaluation_summaries() -> Dict[str, Any]:
    if not EVALUATION_DIR.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation directory not found: {EVALUATION_DIR}",
        )

    summary_files = sorted(EVALUATION_DIR.glob("*summary*.json"))

    summaries = {}

    for file_path in summary_files:
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                summaries[file_path.name] = json.load(file)
        except Exception as error:
            summaries[file_path.name] = {
                "error": f"{type(error).__name__}: {error}"
            }

    return {
        "status": "success",
        "count": len(summaries),
        "summaries": make_json_safe(summaries),
    }


@app.get("/system/architecture")
def get_architecture_description() -> Dict[str, Any]:
    return {
        "status": "success",
        "architecture": {
            "style": "Service Oriented Architecture with REST API Gateway",
            "communication": "REST API using FastAPI over HTTP with JSON request/response",
            "gateway": "api/main.py",
            "services": [
                "Preprocessing Service",
                "Query Refinement Service",
                "Session History Service",
                "TF-IDF Retrieval Service",
                "BM25 Retrieval Service",
                "MiniLM Embedding Retrieval Service",
                "MPNet Embedding Retrieval Service",
                "Parallel Hybrid Retrieval Service",
                "Serial Hybrid Retrieval Service",
                "Dual-Embedding Hybrid Retrieval Service",
                "Four-Model Hybrid Retrieval Service",
                "Ranking and Evaluation Service",
                "SQLite Raw Document Database",
                "Gradio Frontend UI",
            ],
            "new_extra_features": [
                "MPNet full-dataset semantic vector index",
                "Dual-Embedding Hybrid using MiniLM + MPNet with RRF",
                "Four-Model Hybrid using TF-IDF + BM25 + MiniLM + MPNet with weighted RRF",
            ],
            "best_evaluated_model": {
                "name": "Dual-Embedding-Hybrid-RRF",
                "evaluation_scope": "10,000 qrels queries",
                "reason": "It outperformed MiniLM and MPNet on all reported full-evaluation metrics.",
            },
            "benefits": [
                "Clear separation of responsibilities",
                "Loose coupling between UI and backend services",
                "Reusable search endpoints",
                "Maintainable code structure",
                "Extensible API layer for future React or external clients",
            ],
        },
    }
