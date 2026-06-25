from html import escape

import pandas as pd

from ui.ui_core.config import RESULT_COLUMNS


def empty_results_dataframe():
    return pd.DataFrame(columns=RESULT_COLUMNS)


def get_first_existing(result, keys, default=""):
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

    rank = get_first_existing(result, ["rank", "Rank"], index)
    doc_id = get_first_existing(result, ["doc_id", "document_id", "docid", "id", "Doc ID"], "")
    score = get_first_existing(
        result,
        ["score", "similarity_score", "semantic_score", "rrf_score", "bm25_score", "tfidf_score", "Score"],
        ""
    )
    tfidf_rank = get_first_existing(result, ["tfidf_rank", "TF-IDF Rank"], "")
    bm25_rank = get_first_existing(result, ["bm25_rank", "BM25 Rank"], "")
    embedding_rank = get_first_existing(result, ["embedding_rank", "Embedding Rank"], "")
    candidate_source = get_first_existing(result, ["candidate_source", "Candidate Source"], "")
    raw_text = get_first_existing(result, ["raw_text", "text", "document_text", "content", "Raw Text"], "")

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
    if df is None:
        return empty_results_dataframe()

    df = df.copy()

    column_aliases = {
        "Rank": ["Rank", "rank"],
        "Doc ID": ["Doc ID", "doc_id", "document_id", "docid", "id"],
        "Score": ["Score", "score", "similarity_score", "semantic_score", "rrf_score", "bm25_score", "tfidf_score"],
        "TF-IDF Rank": ["TF-IDF Rank", "tfidf_rank"],
        "BM25 Rank": ["BM25 Rank", "bm25_rank"],
        "Embedding Rank": ["Embedding Rank", "embedding_rank"],
        "Candidate Source": ["Candidate Source", "candidate_source"],
        "Raw Text": ["Raw Text", "raw_text", "text", "document_text", "content"]
    }

    output_rows = []

    for _, row in df.iterrows():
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
    if results is None:
        return empty_results_dataframe()

    if isinstance(results, pd.DataFrame):
        return standardize_dataframe_columns(results)

    if isinstance(results, dict):
        for key in ["results", "items", "data", "documents", "hits"]:
            if key in results:
                return results_to_dataframe(results[key])
        return pd.DataFrame([normalize_result(results, 1)], columns=RESULT_COLUMNS)

    try:
        results_list = list(results)
    except TypeError:
        return pd.DataFrame([normalize_result(results, 1)], columns=RESULT_COLUMNS)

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
        reasons.append("The document was ranked by BM25 using term frequency, inverse document frequency, and length normalization.")
    elif model_choice == "Embedding-FAISS":
        reasons.append("The document was retrieved semantically using dense embeddings and FAISS similarity search.")
    elif "Parallel Hybrid" in model_choice:
        reasons.append("The final rank comes from combining multiple independent rankings using Reciprocal Rank Fusion.")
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

        card_html = f"""
        <div class="result-card">
            <div class="card-header">
                <div>
                    <div class="rank-title">Rank {rank}</div>
                    <div class="subtitle">Final ranked result from the selected retrieval model</div>
                </div>
                <div class="doc-id">Doc ID: {doc_id}</div>
            </div>

            <div class="badges">{''.join(badges)}</div>

            <div class="raw-text-title">Raw Text from Database</div>
            <div class="raw-text">{raw_text}</div>

            <details class="show-more-box">
                <summary>Show more details</summary>

                <div class="info-grid">
                    <div class="info-item"><span class="info-label">Model</span><span class="info-value">{model_label}</span></div>
                    <div class="info-item"><span class="info-label">Query used</span><span class="info-value">{query_label}</span></div>
                    <div class="info-item"><span class="info-label">Score type</span><span class="info-value">{score_type}</span></div>
                    <div class="info-item"><span class="info-label">Document length</span><span class="info-value">{word_count} words / {char_count} chars</span></div>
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
