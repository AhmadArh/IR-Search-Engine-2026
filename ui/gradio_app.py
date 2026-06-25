import sys
from pathlib import Path
from functools import lru_cache
from html import escape

import gradio as gr
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from services.tfidf_search_service import TfidfSearchService
from services.bm25_search_service import BM25SearchService
from services.embedding_search_service import EmbeddingSearchService
from services.hybrid_search_service import HybridSearchService
from services.hybrid_three_model_search_service import HybridThreeModelSearchService
from services.serial_hybrid_search_service import SerialHybridSearchService
from services.query_refinement_service import QueryRefinementService


DATASET_OPTIONS = [
    "beir/quora/test"
]

BASIC_ONLY_MODE = "Basic Requirements Only"
BASIC_PLUS_EXTRA_MODE = "Basic + Extra Features"

EXECUTION_MODE_OPTIONS = [
    BASIC_ONLY_MODE,
    BASIC_PLUS_EXTRA_MODE
]

BASIC_MODEL_OPTIONS = [
    "TF-IDF",
    "BM25",
    "Embedding-FAISS"
]

EXTRA_MODEL_OPTIONS = [
    "Parallel Hybrid-RRF-2 (TF-IDF + BM25)",
    "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)",
    "Serial Hybrid"
]

MODEL_OPTIONS = BASIC_MODEL_OPTIONS + EXTRA_MODEL_OPTIONS


SERIAL_SOURCE_OPTIONS = [
    "bm25",
    "tfidf",
    "union"
]


RESULT_COLUMNS = [
    "Rank",
    "Doc ID",
    "Score",
    "TF-IDF Rank",
    "BM25 Rank",
    "Embedding Rank",
    "Candidate Source",
    "Raw Text"
]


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
def get_query_refinement_service():
    print("Loading Query Refinement service...")
    return QueryRefinementService(
        use_wordnet=False,
        enable_spelling_correction=True
    )


def empty_results_dataframe():
    return pd.DataFrame(columns=RESULT_COLUMNS)

def get_allowed_models_for_execution_mode(execution_mode):
    if execution_mode == BASIC_ONLY_MODE:
        return BASIC_MODEL_OPTIONS

    return MODEL_OPTIONS


def update_model_choices(execution_mode):
    allowed_models = get_allowed_models_for_execution_mode(execution_mode)

    if execution_mode == BASIC_ONLY_MODE:
        default_model = "TF-IDF"
    else:
        default_model = "Embedding-FAISS"

    return gr.update(
        choices=allowed_models,
        value=default_model
    )



def get_first_existing(result, keys, default=""):
    """Read a value from dict/object result using several possible key names."""
    if result is None:
        return default

    if isinstance(result, dict):
        for key in keys:
            if key in result and result[key] is not None:
                return result[key]
        return default

    if hasattr(result, "__dict__"):
        result_dict = result.__dict__
        for key in keys:
            if key in result_dict and result_dict[key] is not None:
                return result_dict[key]

    for key in keys:
        if hasattr(result, key):
            value = getattr(result, key)
            if value is not None:
                return value

    return default


def format_score(value):
    if value is None or value == "":
        return ""

    try:
        return round(float(value), 6)
    except Exception:
        return str(value)


def normalize_result(result, index):
    """
    Converts different service result formats into one standard dictionary.
    Supports dict, dataclass/object, tuple/list formats.
    """
    if isinstance(result, (list, tuple)):
        if len(result) >= 4:
            return {
                "Rank": result[0],
                "Doc ID": result[1],
                "Score": format_score(result[2]),
                "TF-IDF Rank": "",
                "BM25 Rank": "",
                "Embedding Rank": "",
                "Candidate Source": "",
                "Raw Text": result[3]
            }

        if len(result) == 3:
            return {
                "Rank": index,
                "Doc ID": result[0],
                "Score": format_score(result[1]),
                "TF-IDF Rank": "",
                "BM25 Rank": "",
                "Embedding Rank": "",
                "Candidate Source": "",
                "Raw Text": result[2]
            }

    rank = get_first_existing(
        result,
        ["rank", "Rank"],
        index
    )

    doc_id = get_first_existing(
        result,
        ["doc_id", "document_id", "docid", "id", "Doc ID"],
        ""
    )

    score = get_first_existing(
        result,
        [
            "score",
            "similarity_score",
            "semantic_score",
            "rrf_score",
            "bm25_score",
            "tfidf_score",
            "Score"
        ],
        ""
    )

    tfidf_rank = get_first_existing(
        result,
        ["tfidf_rank", "TF-IDF Rank"],
        ""
    )

    bm25_rank = get_first_existing(
        result,
        ["bm25_rank", "BM25 Rank"],
        ""
    )

    embedding_rank = get_first_existing(
        result,
        ["embedding_rank", "Embedding Rank"],
        ""
    )

    candidate_source = get_first_existing(
        result,
        ["candidate_source", "Candidate Source"],
        ""
    )

    raw_text = get_first_existing(
        result,
        ["raw_text", "text", "document_text", "content", "Raw Text"],
        ""
    )

    return {
        "Rank": rank,
        "Doc ID": doc_id,
        "Score": format_score(score),
        "TF-IDF Rank": tfidf_rank,
        "BM25 Rank": bm25_rank,
        "Embedding Rank": embedding_rank,
        "Candidate Source": candidate_source,
        "Raw Text": raw_text
    }


def standardize_dataframe_columns(df):
    """Normalize any DataFrame returned by a service to the UI columns."""
    if df is None:
        return empty_results_dataframe()

    df = df.copy()

    column_aliases = {
        "Rank": ["Rank", "rank"],
        "Doc ID": ["Doc ID", "doc_id", "document_id", "docid", "id"],
        "Score": [
            "Score",
            "score",
            "similarity_score",
            "semantic_score",
            "rrf_score",
            "bm25_score",
            "tfidf_score"
        ],
        "TF-IDF Rank": ["TF-IDF Rank", "tfidf_rank"],
        "BM25 Rank": ["BM25 Rank", "bm25_rank"],
        "Embedding Rank": ["Embedding Rank", "embedding_rank"],
        "Candidate Source": ["Candidate Source", "candidate_source"],
        "Raw Text": ["Raw Text", "raw_text", "text", "document_text", "content"]
    }

    output_rows = []

    for index, row in df.iterrows():
        normalized_row = {}

        for output_column, aliases in column_aliases.items():
            value = ""

            for alias in aliases:
                if alias in df.columns and pd.notna(row.get(alias, None)):
                    value = row.get(alias)
                    break

            if output_column == "Rank" and value == "":
                value = len(output_rows) + 1

            if output_column == "Score":
                value = format_score(value)

            normalized_row[output_column] = value

        output_rows.append(normalized_row)

    return pd.DataFrame(output_rows, columns=RESULT_COLUMNS)


def results_to_dataframe(results):
    """Convert service results to a stable DataFrame for Gradio.

    Supports:
    - pandas DataFrame
    - list of dictionaries
    - list of objects/dataclasses
    - list of tuples
    - dictionary with a list under common keys such as results/items/data
    """
    if results is None:
        return empty_results_dataframe()

    if isinstance(results, pd.DataFrame):
        return standardize_dataframe_columns(results)

    if isinstance(results, dict):
        for key in ["results", "items", "data", "documents", "hits"]:
            if key in results:
                return results_to_dataframe(results[key])

        return pd.DataFrame(
            [normalize_result(results, 1)],
            columns=RESULT_COLUMNS
        )

    try:
        results_list = list(results)
    except TypeError:
        return pd.DataFrame(
            [normalize_result(results, 1)],
            columns=RESULT_COLUMNS
        )

    rows = []

    for index, result in enumerate(results_list, start=1):
        rows.append(normalize_result(result, index))

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)

def safe_cell_value(row, column_name):
    value = row.get(column_name, "")
    if pd.isna(value):
        return ""
    return str(value)


def get_score_type(model_choice):
    if model_choice == "TF-IDF":
        return "TF-IDF cosine similarity"

    if model_choice == "BM25":
        return "BM25 relevance score"

    if model_choice == "Embedding-FAISS":
        return "Semantic embedding similarity"

    if "Parallel Hybrid" in model_choice:
        return "RRF fusion score"

    if model_choice == "Serial Hybrid":
        return "Embedding re-ranking similarity"

    return "Retrieval score"


def get_strategy_description(model_choice, candidate_source):
    if model_choice == "TF-IDF":
        return "Vector Space Model using TF-IDF weights."

    if model_choice == "BM25":
        return "Probabilistic lexical retrieval using BM25."

    if model_choice == "Embedding-FAISS":
        return "Semantic search over the full FAISS embedding index."

    if model_choice == "Parallel Hybrid-RRF-2 (TF-IDF + BM25)":
        return "TF-IDF and BM25 retrieve independently, then RRF combines their ranks."

    if model_choice == "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)":
        return "TF-IDF, BM25, and Embedding retrieve independently, then RRF combines their ranks."

    if model_choice == "Serial Hybrid":
        if candidate_source == "bm25":
            return "Stage 1: BM25 candidate generation. Stage 2: Embedding re-ranking."

        if candidate_source == "tfidf":
            return "Stage 1: TF-IDF candidate generation. Stage 2: Embedding re-ranking."

        return "Stage 1: TF-IDF + BM25 union candidates. Stage 2: Embedding re-ranking."

    return "Selected retrieval strategy."


def build_why_result_text(row, model_choice):
    tfidf_rank = safe_cell_value(row, "TF-IDF Rank")
    bm25_rank = safe_cell_value(row, "BM25 Rank")
    embedding_rank = safe_cell_value(row, "Embedding Rank")
    candidate_source = safe_cell_value(row, "Candidate Source")

    reasons = []

    if model_choice == "TF-IDF":
        reasons.append("The document was ranked by lexical similarity using TF-IDF weighting.")

    elif model_choice == "BM25":
        reasons.append("The document was ranked by BM25 based on term frequency, inverse document frequency, and length normalization.")

    elif model_choice == "Embedding-FAISS":
        reasons.append("The document was retrieved semantically using dense embeddings and FAISS similarity search.")

    elif "Parallel Hybrid" in model_choice:
        reasons.append("The final rank comes from combining multiple independent model rankings using Reciprocal Rank Fusion.")

    elif model_choice == "Serial Hybrid":
        reasons.append("The document first entered the candidate pool, then was re-ranked using embedding similarity.")

    if candidate_source:
        reasons.append(f"Candidate source: {candidate_source}.")

    rank_parts = []
    if tfidf_rank:
        rank_parts.append(f"TF-IDF rank {tfidf_rank}")
    if bm25_rank:
        rank_parts.append(f"BM25 rank {bm25_rank}")
    if embedding_rank:
        rank_parts.append(f"Embedding rank {embedding_rank}")

    if rank_parts:
        reasons.append("Supporting ranks: " + ", ".join(rank_parts) + ".")

    return " ".join(reasons)


def results_to_cards_html(results_df, model_choice, query_used):
    """Create card-style HTML for the top results with Show more details section."""
    if results_df is None or results_df.empty:
        return """
        <div class="empty-box">
            No results found.
        </div>
        """

    score_type = escape(get_score_type(model_choice))
    model_label = escape(str(model_choice))
    query_label = escape(str(query_used))

    cards = ["<div class='cards-wrapper'>"]

    for _, row in results_df.iterrows():
        rank = escape(safe_cell_value(row, "Rank"))
        doc_id = escape(safe_cell_value(row, "Doc ID"))
        score = escape(safe_cell_value(row, "Score"))
        tfidf_rank = escape(safe_cell_value(row, "TF-IDF Rank"))
        bm25_rank = escape(safe_cell_value(row, "BM25 Rank"))
        embedding_rank = escape(safe_cell_value(row, "Embedding Rank"))
        candidate_source = escape(safe_cell_value(row, "Candidate Source"))
        raw_text_original = safe_cell_value(row, "Raw Text")
        raw_text = escape(raw_text_original)

        word_count = len(raw_text_original.split()) if raw_text_original else 0
        char_count = len(raw_text_original) if raw_text_original else 0
        strategy_description = escape(get_strategy_description(model_choice, candidate_source))
        why_text = escape(build_why_result_text(row, model_choice))

        badges = []

        if score:
            badges.append(f"<span class='badge primary-badge'>Score: {score}</span>")
        if tfidf_rank:
            badges.append(f"<span class='badge'>TF-IDF Rank: {tfidf_rank}</span>")
        if bm25_rank:
            badges.append(f"<span class='badge'>BM25 Rank: {bm25_rank}</span>")
        if embedding_rank:
            badges.append(f"<span class='badge'>Embedding Rank: {embedding_rank}</span>")
        if candidate_source:
            badges.append(f"<span class='badge'>Candidate Source: {candidate_source}</span>")

        badges_html = "".join(badges)

        card_html = f"""
        <div class="result-card">
            <div class="card-header">
                <div>
                    <div class="rank-title">Rank {rank}</div>
                    <div class="subtitle">Final ranked result from the selected retrieval model</div>
                </div>
                <div class="doc-id">Doc ID: {doc_id}</div>
            </div>

            <div class="badges">{badges_html}</div>

            <div class="raw-text-title">Raw Text from Database</div>
            <div class="raw-text">{raw_text}</div>

            <details class="show-more-box">
                <summary>Show more details</summary>

                <div class="info-grid">
                    <div class="info-item">
                        <span class="info-label">Model</span>
                        <span class="info-value">{model_label}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Query used</span>
                        <span class="info-value">{query_label}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Score type</span>
                        <span class="info-value">{score_type}</span>
                    </div>
                    <div class="info-item">
                        <span class="info-label">Document length</span>
                        <span class="info-value">{word_count} words / {char_count} chars</span>
                    </div>
                </div>

                <div class="strategy-box">
                    <div class="section-title">Retrieval Strategy</div>
                    <div class="strategy-text">{strategy_description}</div>
                </div>

                <div class="why-box">
                    <div class="section-title">Why this result?</div>
                    <div class="why-text">{why_text}</div>
                </div>
            </details>
        </div>
        """
        cards.append(card_html)

    cards.append("</div>")
    return "\n".join(cards)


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
    expanded_query = refinement_output.get("expanded_query", "")
    spelling_corrections = refinement_output.get("spelling_corrections", {})
    manual_expansions = refinement_output.get("manual_expansions", {})

    final_query = refined_query or corrected_query or normalized_query or query

    markdown = (
        "### Query Refinement Output\n"
        f"- Original query: `{original_query}`\n"
        f"- Normalized query: `{normalized_query}`\n"
        f"- Corrected query: `{corrected_query}`\n"
        f"- Refined query used for search: `{final_query}`\n"
        f"- Expanded query: `{expanded_query}`\n"
        f"- Spelling corrections: `{spelling_corrections}`\n"
        f"- Manual expansions: `{manual_expansions}`"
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
    bm25_b
):
    if model_choice == "TF-IDF":
        service = get_tfidf_service()
        return service.search(query=query, top_k=top_k)

    if model_choice == "BM25":
        service = get_bm25_service()

        # If the current BM25 implementation supports runtime params, apply them.
        try:
            service.bm25.k1 = bm25_k1
            service.bm25.b = bm25_b
        except Exception:
            pass

        return service.search(query=query, top_k=top_k)

    if model_choice == "Embedding-FAISS":
        service = get_embedding_service()
        return service.search(query=query, top_k=top_k)

    if model_choice == "Parallel Hybrid-RRF-2 (TF-IDF + BM25)":
        service = get_hybrid_rrf_2_service()

        try:
            return service.search(
                query=query,
                top_k=top_k,
                candidate_pool_size=candidate_pool_size,
                rrf_k=rrf_k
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
                rrf_k=rrf_k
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

    raise ValueError(f"Unknown model choice: {model_choice}")


def search_interface(
    query,
    dataset_choice,
    execution_mode,
    model_choice,
    top_k,
    use_query_refinement,
    rrf_k,
    candidate_pool_size,
    serial_candidate_source,
    bm25_k1,
    bm25_b
):
    query = str(query).strip()
    dataset_choice = str(dataset_choice).strip()
    execution_mode = str(execution_mode).strip()

    if not query:
        return (
            "### Error\nPlease enter a search query.",
            "<div class='empty-box'>Please enter a search query.</div>",
            empty_results_dataframe(),
            "No query was provided."
        )

    if dataset_choice not in DATASET_OPTIONS:
        return (
            "### Error\nUnsupported dataset selected.",
            "<div class='empty-box'>Unsupported dataset selected.</div>",
            empty_results_dataframe(),
            f"Unsupported dataset: {dataset_choice}"
        )

    if execution_mode not in EXECUTION_MODE_OPTIONS:
        return (
            "### Error\nUnsupported execution mode selected.",
            "<div class='empty-box'>Unsupported execution mode selected.</div>",
            empty_results_dataframe(),
            f"Unsupported execution mode: {execution_mode}"
        )

    # Basic-only mode disables extra features and restricts retrieval models
    # to the core required models: TF-IDF, BM25, and Embedding-FAISS.
    if execution_mode == BASIC_ONLY_MODE:
        use_query_refinement = False
        if model_choice not in BASIC_MODEL_OPTIONS:
            model_choice = "TF-IDF"

    try:
        final_query, query_markdown = refine_query_if_enabled(
            query=query,
            use_query_refinement=use_query_refinement
        )

        query_markdown += (
            f"\n- Dataset selected: `{dataset_choice}`"
            f"\n- Execution mode: `{execution_mode}`"
        )

        if execution_mode == BASIC_ONLY_MODE:
            query_markdown += "\n- Extra features: `Disabled in Basic Requirements Only mode`"
        else:
            query_markdown += "\n- Extra features: `Available`"

        results = run_model_search(
            model_choice=model_choice,
            query=final_query,
            top_k=int(top_k),
            rrf_k=int(rrf_k),
            candidate_pool_size=int(candidate_pool_size),
            serial_candidate_source=serial_candidate_source,
            bm25_k1=float(bm25_k1),
            bm25_b=float(bm25_b)
        )

        try:
            print("DEBUG - Result container type:", type(results))
            print("DEBUG - Number of results:", len(results))

            if isinstance(results, pd.DataFrame):
                print("DEBUG - Result DataFrame columns:", list(results.columns))
                if not results.empty:
                    print("DEBUG - First result row:", results.iloc[0].to_dict())
            else:
                results_preview = list(results) if not isinstance(results, list) else results
                if results_preview:
                    print("DEBUG - First result type:", type(results_preview[0]))
                    print("DEBUG - First result value:", results_preview[0])

        except Exception as debug_error:
            print("DEBUG - Could not inspect results:", debug_error)

        results_df = results_to_dataframe(results)
        results_cards_html = results_to_cards_html(results_df, model_choice, final_query)

        summary_markdown = (
            "### Search Summary\n"
            f"- Dataset: `{dataset_choice}`\n"
            f"- Execution mode: `{execution_mode}`\n"
            f"- Selected model: `{model_choice}`\n"
            f"- Original query: `{query}`\n"
            f"- Query used: `{final_query}`\n"
            f"- Query refinement active: `{use_query_refinement}`\n"
            f"- Top K: `{top_k}`\n"
            f"- Results returned: `{len(results_df)}`\n"
            f"- Serial candidate source: `{serial_candidate_source}`\n"
            f"- RRF K: `{rrf_k}`\n"
            f"- Candidate pool size: `{candidate_pool_size}`\n"
            f"- BM25 k1: `{bm25_k1}`\n"
            f"- BM25 b: `{bm25_b}`"
        )

        return query_markdown, results_cards_html, results_df, summary_markdown

    except Exception as error:
        error_message = (
            "### Runtime Error\n"
            f"```text\n{type(error).__name__}: {error}\n```"
        )

        return (
            error_message,
            "<div class='empty-box'>Search failed. Check the terminal for details.</div>",
            empty_results_dataframe(),
            "Search failed. Check the terminal for details."
        )

CUSTOM_CSS = """
.hero {
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 18px;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
    color: white;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
}
.hero h1 {
    margin: 0 0 6px 0;
    font-size: 30px;
    font-weight: 800;
}
.hero p {
    margin: 0;
    color: #dbeafe;
    font-size: 15px;
    line-height: 1.6;
}
.stats-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}
.stat-card {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    background: #ffffff;
    padding: 14px 16px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}
.stat-label {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.stat-value {
    color: #0f172a;
    font-size: 18px;
    font-weight: 800;
}
.section-title-ui {
    font-size: 18px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 8px;
}
.section-note-ui {
    font-size: 13px;
    color: #64748b;
    margin-bottom: 12px;
    line-height: 1.5;
}
.result-card {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 14px;
    background: #ffffff;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}
.card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
}
.rank-title {
    font-size: 18px;
    font-weight: 700;
    color: #1f2937;
}
.doc-id {
    font-size: 14px;
    color: #374151;
    background: #f3f4f6;
    padding: 5px 9px;
    border-radius: 999px;
    font-family: monospace;
}
.badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}
.badge {
    display: inline-block;
    font-size: 12px;
    color: #1d4ed8;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 4px 8px;
    font-family: monospace;
}
.primary-badge {
    color: #065f46;
    background: #ecfdf5;
    border-color: #a7f3d0;
    font-weight: 700;
}
.raw-text-title {
    font-size: 13px;
    font-weight: 700;
    color: #4b5563;
    margin-bottom: 6px;
}
.raw-text {
    font-size: 15px;
    line-height: 1.65;
    color: #111827;
    background: #f9fafb;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #f3f4f6;
    white-space: pre-wrap;
}
.subtitle {
    font-size: 12px;
    color: #6b7280;
    margin-top: 3px;
}
.info-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin: 12px 0;
}
.info-item {
    border: 1px solid #e5e7eb;
    background: #f8fafc;
    border-radius: 10px;
    padding: 10px;
}
.info-label {
    display: block;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 4px;
}
.info-value {
    display: block;
    font-size: 13px;
    color: #0f172a;
    font-family: monospace;
    overflow-wrap: anywhere;
}
.strategy-box, .why-box {
    border-left: 4px solid #93c5fd;
    background: #eff6ff;
    padding: 10px 12px;
    border-radius: 10px;
    margin-bottom: 10px;
}
.why-box {
    border-left-color: #a7f3d0;
    background: #ecfdf5;
}
.section-title {
    font-size: 13px;
    font-weight: 800;
    color: #1f2937;
    margin-bottom: 4px;
}
.strategy-text, .why-text {
    font-size: 13px;
    color: #334155;
    line-height: 1.5;
}
.show-more-box {
    margin-top: 12px;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    background: #f8fafc;
    padding: 0;
}
.show-more-box summary {
    cursor: pointer;
    user-select: none;
    padding: 10px 12px;
    font-size: 13px;
    font-weight: 700;
    color: #2563eb;
    list-style: none;
}
.show-more-box summary::-webkit-details-marker {
    display: none;
}
.show-more-box summary::after {
    content: " ▼";
    font-size: 11px;
    color: #64748b;
}
.show-more-box[open] summary::after {
    content: " ▲";
}
.show-more-box[open] {
    padding-bottom: 10px;
}
.show-more-box .info-grid,
.show-more-box .strategy-box,
.show-more-box .why-box {
    margin-left: 12px;
    margin-right: 12px;
}
.empty-box {
    border: 1px dashed #cbd5e1;
    border-radius: 12px;
    padding: 16px;
    background: #f8fafc;
    color: #475569;
}
@media (max-width: 900px) {
    .stats-row {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
"""


def build_app():
    with gr.Blocks(title="IR Search Engine 2026") as demo:
        gr.HTML(
            """
            <div class="hero">
                <h1>🔎 Information Retrieval Search Engine 2026</h1>
                <p>
                    واجهة بحث موحدة لتجربة TF-IDF, BM25, Embedding-FAISS, Parallel Hybrid,
                    Serial Hybrid, و Query Refinement مع عرض النص الأصلي من قاعدة البيانات.
                </p>
            </div>
            """
        )

        gr.HTML(
            """
            <div class="stats-row">
                <div class="stat-card">
                    <div class="stat-label">Dataset</div>
                    <div class="stat-value">beir/quora/test</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Documents</div>
                    <div class="stat-value">522,931</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Queries</div>
                    <div class="stat-value">10,000</div>
                </div>
                <div class="stat-card">
                    <div class="stat-label">Qrels</div>
                    <div class="stat-value">15,675</div>
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1):
                gr.Markdown(
                    """
                    <div class="section-title-ui">1) Search configuration</div>
                    <div class="section-note-ui">
                    اختر مجموعة البيانات، نمط التنفيذ، والنموذج قبل تنفيذ الاستعلام.
                    </div>
                    """
                )

                dataset_choice = gr.Dropdown(
                    label="Dataset",
                    choices=DATASET_OPTIONS,
                    value="beir/quora/test",
                    info="The current project uses one full dataset."
                )

                execution_mode = gr.Radio(
                    label="Execution Mode",
                    choices=EXECUTION_MODE_OPTIONS,
                    value=BASIC_PLUS_EXTRA_MODE,
                    info="Basic Only: TF-IDF, BM25, Embedding. Basic + Extra: Hybrid and Query Refinement."
                )

                model_choice = gr.Dropdown(
                    label="Retrieval / Hybrid Model",
                    choices=MODEL_OPTIONS,
                    value="Embedding-FAISS"
                )

                top_k = gr.Slider(
                    label="Top K Results",
                    minimum=1,
                    maximum=20,
                    step=1,
                    value=10
                )

                use_query_refinement = gr.Checkbox(
                    label="Use Query Refinement",
                    value=False
                )

            with gr.Column(scale=1):
                gr.Markdown(
                    """
                    <div class="section-title-ui">2) User query</div>
                    <div class="section-note-ui">
                    اكتب الاستعلام ثم اضغط Search. النتائج ستظهر كبطاقات واضحة مع النص الأصلي من قاعدة البيانات.
                    </div>
                    """
                )

                query_input = gr.Textbox(
                    label="Search Query",
                    value="story of kohinoor diamond",
                    lines=5,
                    placeholder="Enter your search query here..."
                )

                search_button = gr.Button("Search", variant="primary", size="lg")

                gr.Markdown(
                    """
                    **Quick demo queries:**  
                    `story of kohinoor diamond`  
                    `how can I invest money in stocks`  
                    `stor of kohinor diamnd` مع Query Refinement
                    """
                )

        with gr.Accordion("Advanced Parameters", open=False):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### BM25 Parameters")

                    bm25_k1 = gr.Slider(
                        label="BM25 k1",
                        minimum=0.5,
                        maximum=3.0,
                        step=0.1,
                        value=1.5
                    )

                    bm25_b = gr.Slider(
                        label="BM25 b",
                        minimum=0.0,
                        maximum=1.0,
                        step=0.05,
                        value=0.75
                    )

                with gr.Column():
                    gr.Markdown("### Parallel Hybrid Parameters")

                    rrf_k = gr.Slider(
                        label="RRF K",
                        minimum=10,
                        maximum=100,
                        step=5,
                        value=60
                    )

                    candidate_pool_size = gr.Slider(
                        label="Candidate Pool Size",
                        minimum=20,
                        maximum=500,
                        step=20,
                        value=100
                    )

                with gr.Column():
                    gr.Markdown("### Serial Hybrid Parameters")

                    serial_candidate_source = gr.Dropdown(
                        label="Serial Candidate Source",
                        choices=SERIAL_SOURCE_OPTIONS,
                        value="union"
                    )

                    gr.Markdown(
                        """
                        - `bm25`: BM25 candidates → Embedding re-ranking  
                        - `tfidf`: TF-IDF candidates → Embedding re-ranking  
                        - `union`: TF-IDF + BM25 candidates → Embedding re-ranking
                        """
                    )

        gr.Markdown("## Search Results")
        with gr.Row():
            result_cards = gr.HTML(label="Result Cards")

        with gr.Accordion("Query Processing", open=False):
            query_output = gr.Markdown(label="Query Processing")

        with gr.Accordion("Search Summary", open=False):
            search_summary = gr.Markdown(label="Search Summary")

        with gr.Accordion("Table View", open=False):
            results_table = gr.Dataframe(
                label="Search Results Table",
                wrap=True,
                interactive=False
            )

        with gr.Accordion("Sample Queries", open=False):
            gr.Examples(
                examples=[
                    ["story of kohinoor diamond", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, "Embedding-FAISS", 10, False, 60, 100, "union", 1.5, 0.75],
                    ["how can I invest money in stocks", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, "Serial Hybrid", 10, False, 60, 100, "bm25", 1.5, 0.75],
                    ["pyhon progaming", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, "Embedding-FAISS", 10, True, 60, 100, "union", 1.5, 0.75],
                    ["stor of kohinor diamnd", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, "Serial Hybrid", 10, True, 60, 100, "union", 1.5, 0.75],
                    ["what is information retrieval", "beir/quora/test", BASIC_ONLY_MODE, "TF-IDF", 10, False, 60, 100, "union", 1.5, 0.75]
                ],
                inputs=[
                    query_input,
                    dataset_choice,
                    execution_mode,
                    model_choice,
                    top_k,
                    use_query_refinement,
                    rrf_k,
                    candidate_pool_size,
                    serial_candidate_source,
                    bm25_k1,
                    bm25_b
                ]
            )

        execution_mode.change(
            fn=update_model_choices,
            inputs=execution_mode,
            outputs=model_choice
        )

        search_button.click(
            fn=search_interface,
            inputs=[
                query_input,
                dataset_choice,
                execution_mode,
                model_choice,
                top_k,
                use_query_refinement,
                rrf_k,
                candidate_pool_size,
                serial_candidate_source,
                bm25_k1,
                bm25_b
            ],
            outputs=[
                query_output,
                result_cards,
                results_table,
                search_summary
            ]
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.queue()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
      ##  auth=("ahmad", "1234"),
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS
    )
