import gradio as gr

from services.session_history_service import SessionHistoryService
try:
    from ui.ui_core.api_client import api_search, api_suggest
except ImportError:
    from ui.ui_core.api_client import api_search
    api_suggest = None

from ui.ui_core.config import (
    DATASET_OPTIONS,
    BASIC_ONLY_MODE,
    BASIC_PLUS_EXTRA_MODE,
    EXECUTION_MODE_OPTIONS,
    BASIC_MODEL_OPTIONS,
    MODEL_OPTIONS,
    SERIAL_SOURCE_OPTIONS,
)
from ui.ui_core.result_formatting import empty_results_dataframe, results_to_dataframe, results_to_cards_html
try:
    from ui.ui_core.services import (
        refine_query_if_enabled,
        run_model_search,
        get_search_suggestions,
        run_topic_detection_on_results,
    )
except ImportError:
    from ui.ui_core.services import refine_query_if_enabled, run_model_search
    get_search_suggestions = None
    run_topic_detection_on_results = None


# Best model according to the full 10,000-query evaluation.
# Kept here as a safe fallback even if config.py does not define DEFAULT_MODEL.
RECOMMENDED_EXTRA_MODEL = "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)"
MPNET_MODEL = "MPNet-FAISS"
FOUR_MODEL = "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)"


session_history_service = SessionHistoryService(
    max_history_queries=5,
    max_history_terms=8,
    min_token_length=3,
    lexical_repeat_factor=2,
)


def get_allowed_models_for_execution_mode(execution_mode):
    if execution_mode == BASIC_ONLY_MODE:
        return BASIC_MODEL_OPTIONS
    return MODEL_OPTIONS


def get_default_model_for_execution_mode(execution_mode):
    if execution_mode == BASIC_ONLY_MODE:
        return "TF-IDF"

    if RECOMMENDED_EXTRA_MODEL in MODEL_OPTIONS:
        return RECOMMENDED_EXTRA_MODEL

    if "Embedding-FAISS" in MODEL_OPTIONS:
        return "Embedding-FAISS"

    return MODEL_OPTIONS[0] if MODEL_OPTIONS else "TF-IDF"


def update_model_choices(execution_mode):
    allowed_models = get_allowed_models_for_execution_mode(execution_mode)
    default_model = get_default_model_for_execution_mode(execution_mode)

    if default_model not in allowed_models:
        default_model = allowed_models[0] if allowed_models else None

    return gr.update(choices=allowed_models, value=default_model)


def infer_session_history_mode(model_choice):
    """
    Choose how session terms are weighted depending on the selected model.
    """
    if model_choice in ["TF-IDF", "BM25"]:
        return "lexical"

    if "Hybrid" in str(model_choice):
        return "hybrid"

    return "embedding"


def format_session_history(history_queries):
    history_queries = history_queries or []

    if not history_queries:
        return (
            "### Session History\n"
            "No previous queries in this session yet."
        )

    lines = ["### Session History"]
    for index, query in enumerate(history_queries, start=1):
        lines.append(f"{index}. `{query}`")

    return "\n".join(lines)


def clear_session_history():
    return [], (
        "### Session History\n"
        "Session history cleared."
    )


def format_suggestions_markdown(query, suggestions, backend_mode):
    query = str(query or "").strip()
    suggestions = suggestions or []

    if not query:
        return (
            "### Search Suggestions\n"
            "اكتب الاستعلام داخل مربع **Search Query** أولاً، ثم اضغط **Get Suggestions**."
        )

    if not suggestions:
        return (
            "### Search Suggestions\n"
            f"- Source query: `{query}`\n"
            f"- Backend: `{backend_mode}`\n"
            "- No suggestions found."
        )

    lines = [
        "### Search Suggestions",
        f"- Source query: `{query}`",
        f"- Backend: `{backend_mode}`",
        f"- Suggestions returned: `{len(suggestions)}`",
        "",
        "اختر اقتراحاً من القائمة ثم اضغط **Use Selected Suggestion** لوضعه داخل مربع Search Query.",
        "",
    ]

    for index, suggestion in enumerate(suggestions, start=1):
        lines.append(f"{index}. `{suggestion}`")

    return "\n".join(lines)


def search_suggestions_interface(query, use_search_suggestions, use_rest_api_backend):
    query = str(query or "").strip()

    if not use_search_suggestions:
        markdown = (
            "### Search Suggestions\n"
            "فعّل خيار **Use Search Suggestions** أولاً، ثم اضغط **Get Suggestions**."
        )
        return gr.update(choices=[], value=None), markdown

    if len(query) < 2:
        markdown = (
            "### Search Suggestions\n"
            "اكتب حرفين على الأقل داخل مربع **Search Query** للحصول على اقتراحات."
        )
        return gr.update(choices=[], value=None), markdown

    try:
        if use_rest_api_backend:
            if api_suggest is None:
                raise RuntimeError(
                    "api_suggest is not available. Add it to ui/ui_core/api_client.py first."
                )

            api_response = api_suggest(
                prefix=query,
                max_suggestions=10,
            )
            suggestions = api_response.get("suggestions", [])
            backend_mode = "FastAPI REST API (/suggestions)"
        else:
            if get_search_suggestions is None:
                raise RuntimeError(
                    "get_search_suggestions is not available. Add it to ui/ui_core/services.py first."
                )

            suggestions = get_search_suggestions(
                prefix=query,
                max_suggestions=10,
            )
            backend_mode = "Direct Python Service Calls"

        suggestions = [str(item) for item in (suggestions or []) if str(item).strip()]
        selected_value = suggestions[0] if suggestions else None

        return (
            gr.update(choices=suggestions, value=selected_value),
            format_suggestions_markdown(query, suggestions, backend_mode),
        )

    except Exception as error:
        error_markdown = (
            "### Search Suggestions Error\n"
            f"```text\n{type(error).__name__}: {error}\n```\n"
            "ملاحظة: عند تفعيل **Use REST API Backend (FastAPI)** يجب تشغيل FastAPI في نافذة ثانية على المنفذ 8000."
        )

        return gr.update(choices=[], value=None), error_markdown


def apply_selected_suggestion(selected_suggestion, current_query):
    selected_suggestion = str(selected_suggestion or "").strip()

    if selected_suggestion:
        return selected_suggestion

    return current_query


def search_interface(
    query,
    dataset_choice,
    execution_mode,
    model_choice,
    top_k,
    use_query_refinement,
    use_session_history,
    use_rest_api_backend,
    history_queries,
    rrf_k,
    candidate_pool_size,
    serial_candidate_source,
    bm25_k1,
    bm25_b,
    tfidf_weight,
    bm25_weight,
    embedding_weight,
    minilm_weight,
    mpnet_weight,
    use_topic_detection,
    topic_count,
    topic_top_words
):
    query = str(query).strip()
    dataset_choice = str(dataset_choice).strip()
    execution_mode = str(execution_mode).strip()
    history_queries = history_queries or []

    if not query:
        return (
            "### Error\nPlease enter a search query.",
            "<div class='empty-box'>Please enter a search query.</div>",
            empty_results_dataframe(),
            "No query was provided.",
            history_queries,
            format_session_history(history_queries),
            "### Topic Detection on Retrieved Results\nSearch was not executed, so Topic Detection did not run.",
            None
        )

    if dataset_choice not in DATASET_OPTIONS:
        return (
            "### Error\nUnsupported dataset selected.",
            "<div class='empty-box'>Unsupported dataset selected.</div>",
            empty_results_dataframe(),
            f"Unsupported dataset: {dataset_choice}",
            history_queries,
            format_session_history(history_queries),
            "### Topic Detection on Retrieved Results\nSearch was not executed, so Topic Detection did not run.",
            None
        )

    if execution_mode not in EXECUTION_MODE_OPTIONS:
        return (
            "### Error\nUnsupported execution mode selected.",
            "<div class='empty-box'>Unsupported execution mode selected.</div>",
            empty_results_dataframe(),
            f"Unsupported execution mode: {execution_mode}",
            history_queries,
            format_session_history(history_queries),
            "### Topic Detection on Retrieved Results\nSearch was not executed, so Topic Detection did not run.",
            None
        )

    if execution_mode == BASIC_ONLY_MODE:
      
        use_session_history = False
        if model_choice not in BASIC_MODEL_OPTIONS:
            model_choice = "TF-IDF"

    try:
        # 1) Build query using session history before search
        session_query = query
        session_info = {
            "original_query": query,
            "history_queries": history_queries,
            "history_terms": [],
            "contextual_query": query,
            "mode": "disabled",
            "decision": "disabled",
            "reason": "Session history is disabled.",
            "similarity_score": 0.0,
            "overlap_terms": [],
            "is_generic_followup": False,
            "should_reset_history": False,
        }

        if use_session_history:
            session_mode = infer_session_history_mode(model_choice)
            session_info = session_history_service.build_contextual_query(
                current_query=query,
                history_queries=history_queries,
                mode=session_mode
            )
            session_query = session_info["contextual_query"]

        # 2) Apply query refinement after session weighting
        final_query, query_markdown = refine_query_if_enabled(
            query=session_query,
            use_query_refinement=use_query_refinement
        )

        query_markdown += (
            "\n\n### Session History Query Weighting\n"
            f"- Session history active: `{use_session_history}`\n"
            f"- Session weighting mode: `{session_info.get('mode', 'disabled')}`\n"
            f"- Session decision: `{session_info.get('decision', 'disabled')}`\n"
            f"- Decision reason: `{session_info.get('reason', 'Session history is disabled.')}`\n"
            f"- Similarity score: `{session_info.get('similarity_score', 0.0):.4f}`\n"
            f"- Overlap terms: `{', '.join(session_info.get('overlap_terms', [])) if session_info.get('overlap_terms') else 'None'}`\n"
            f"- Generic follow-up: `{session_info.get('is_generic_followup', False)}`\n"
            f"- Reset history after this query: `{session_info.get('should_reset_history', False)}`\n"
            f"- Original user query: `{query}`\n"
            f"- Query after session weighting: `{session_query}`\n"
            f"- Final query used for search: `{final_query}`\n"
            f"- History terms added: `{', '.join(session_info.get('history_terms', [])) if session_info.get('history_terms') else 'None'}`"
        )

        if session_info.get("history_queries"):
            query_markdown += "\n- Previous session queries used:"
            for old_query in session_info["history_queries"]:
                query_markdown += f"\n  - `{old_query}`"
        else:
            query_markdown += "\n- Previous session queries used: `None`"

        query_markdown += (
            f"\n\n### Search Configuration"
            f"\n- Dataset selected: `{dataset_choice}`"
            f"\n- Execution mode: `{execution_mode}`"
        )

        if execution_mode == BASIC_ONLY_MODE:
            query_markdown += (
            "\n- Extra features: `Disabled in Basic Requirements Only mode except Query Refinement if enabled`"
            f"\n- Query refinement allowed in Basic Only: `{use_query_refinement}`"
            )
        else:
             query_markdown += "\n- Extra features: `Available`"

        # 3) Run selected retrieval model either directly or through FastAPI
        backend_mode = "FastAPI REST API" if use_rest_api_backend else "Direct Python Service Calls"

        if use_rest_api_backend:
            api_response = api_search(
                query=final_query,
                model_choice=model_choice,
                dataset_choice=dataset_choice,
                top_k=int(top_k),
                use_query_refinement=False,
                rrf_k=int(rrf_k),
                candidate_pool_size=int(candidate_pool_size),
                serial_candidate_source=serial_candidate_source,
                bm25_k1=float(bm25_k1),
                bm25_b=float(bm25_b),
            )

            final_query = api_response.get("final_query", final_query)
            results = api_response.get("results", [])

            query_markdown += (
                "\n\n### REST API Backend\n"
                "- Backend communication: `FastAPI REST API`\n"
                "- API endpoint used: `POST /search`\n"
                "- API status: `success`\n"
                "- Note: Query processing was prepared by the UI, then retrieval was executed through the REST API Gateway."
            )
        else:
            results = run_model_search(
                model_choice=model_choice,
                query=final_query,
                top_k=int(top_k),
                rrf_k=int(rrf_k),
                candidate_pool_size=int(candidate_pool_size),
                serial_candidate_source=serial_candidate_source,
                bm25_k1=float(bm25_k1),
                bm25_b=float(bm25_b),
                tfidf_weight=float(tfidf_weight),
                bm25_weight=float(bm25_weight),
                embedding_weight=float(embedding_weight),
                minilm_weight=float(minilm_weight),
                mpnet_weight=float(mpnet_weight)
            )

        results_df = results_to_dataframe(results)
        results_cards_html = results_to_cards_html(results_df, model_choice, final_query)

        # Topic Detection is intentionally analysis-only:
        # search results are produced first, then this feature analyzes them.
        # It does not change ranking, scores, or retrieved documents.
        if "FAISS" in str(model_choice):
            vector_or_hybrid_note = "Vector Store / FAISS retrieval produced the ranked results before topic analysis."
        elif "Hybrid" in str(model_choice):
            vector_or_hybrid_note = "Hybrid retrieval produced the fused ranked results before topic analysis."
        else:
            vector_or_hybrid_note = "Lexical retrieval produced the ranked results before topic analysis."

        topic_feature_context = {
            "selected_model": model_choice,
            "query_refinement_active": bool(use_query_refinement),
            "session_history_active": bool(use_session_history),
            "vector_or_hybrid_note": vector_or_hybrid_note,
            "final_query": final_query,
        }

        if run_topic_detection_on_results is None:
            topic_markdown = (
                "### Topic Detection on Retrieved Results\n"
                "Topic Detection service is not available. "
                "Make sure `services/topic_detection_service.py` exists and "
                "`ui/ui_core/services.py` exposes `run_topic_detection_on_results`."
            )
            topic_chart_path = None
        else:
            topic_markdown, topic_chart_path = run_topic_detection_on_results(
                results=results,
                use_topic_detection=bool(use_topic_detection),
                n_topics=int(topic_count),
                top_words=int(topic_top_words),
                feature_context=topic_feature_context,
            )

        # 4) Update session history after successful search
        updated_history = session_history_service.update_history(
            history_queries=history_queries,
            current_query=query,
            reset_history=session_info.get("should_reset_history", False)
        )

        session_history_markdown = format_session_history(updated_history)

        summary_markdown = (
            "### Search Summary\n"
            f"- Dataset: `{dataset_choice}`\n"
            f"- Execution mode: `{execution_mode}`\n"
            f"- Selected model: `{model_choice}`\n"
            f"- Backend communication: `{backend_mode}`\n"
            f"- Original query: `{query}`\n"
            f"- Query after session weighting: `{session_query}`\n"
            f"- Query used: `{final_query}`\n"
            f"- Query refinement active: `{use_query_refinement}`\n"
            f"- Session history active: `{use_session_history}`\n"
            f"- Session decision: `{session_info.get('decision', 'disabled')}`\n"
            f"- Session history terms added: `{', '.join(session_info.get('history_terms', [])) if session_info.get('history_terms') else 'None'}`\n"
            f"- REST API backend active: `{use_rest_api_backend}`\n"
            f"- Top K: `{top_k}`\n"
            f"- Results returned: `{len(results_df)}`\n"
            f"- Serial candidate source: `{serial_candidate_source}`\n"
            f"- RRF K: `{rrf_k}`\n"
            f"- Candidate pool size: `{candidate_pool_size}`\n"
            f"- BM25 k1: `{bm25_k1}`\n"
            f"- BM25 b: `{bm25_b}`"
        )

        if use_rest_api_backend:
            summary_markdown += (
                "\n- Hybrid fusion weights: `Not sent in REST API mode; REST uses the old stable API parameters only`"
            )
        else:
            summary_markdown += (
                f"\n- TF-IDF fusion weight: `{tfidf_weight}`"
                f"\n- BM25 fusion weight: `{bm25_weight}`"
                f"\n- Embedding fusion weight: `{embedding_weight}`"
                f"\n- MiniLM fusion weight: `{minilm_weight}`"
                f"\n- MPNet fusion weight: `{mpnet_weight}`"
            )

        summary_markdown += (
            f"\n- Topic Detection active: `{use_topic_detection}`"
            "\n- Topic Detection role: `Analysis only after retrieval; it does not change ranking, scores, or retrieved documents`"
            "\n- Extra-features pipeline: `Query Refinement / Session History → Vector or Hybrid Retrieval → Topic Detection Analysis`"
            "\n- Topic labels: `Suggested from top terms, not fixed supervised categories`"
        )

        return (
            query_markdown,
            results_cards_html,
            results_df,
            summary_markdown,
            updated_history,
            session_history_markdown,
            topic_markdown,
            topic_chart_path
        )

    except Exception as error:
        error_message = (
            "### Runtime Error\n"
            f"```text\n{type(error).__name__}: {error}\n```"
        )
        return (
            error_message,
            "<div class='empty-box'>Search failed. Check the terminal for details.</div>",
            empty_results_dataframe(),
            "Search failed. Check the terminal for details.",
            history_queries,
            format_session_history(history_queries),
            "### Topic Detection on Retrieved Results\nSearch was not executed, so Topic Detection did not run.",
            None
        )


def build_search_tab():
    gr.HTML(
        """
        <div class="stats-row">
            <div class="stat-card"><div class="stat-label">Dataset</div><div class="stat-value">beir/quora/test</div></div>
            <div class="stat-card"><div class="stat-label">Documents</div><div class="stat-value">522,931</div></div>
            <div class="stat-card"><div class="stat-label">Queries</div><div class="stat-value">10,000</div></div>
            <div class="stat-card"><div class="stat-label">Best Model</div><div class="stat-value">Dual Hybrid</div></div>
        </div>
        """
    )

    session_history_state = gr.State([])

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            gr.Markdown(
                """
                <div class="section-title-ui">1) Search configuration</div>
                <div class="section-note-ui">اختر مجموعة البيانات، نمط التنفيذ، والنموذج قبل تنفيذ الاستعلام.</div>
                """
            )
            dataset_choice = gr.Dropdown(label="Dataset", choices=DATASET_OPTIONS, value="beir/quora/test")
            execution_mode = gr.Radio(
                label="Execution Mode",
                choices=EXECUTION_MODE_OPTIONS,
                value=BASIC_PLUS_EXTRA_MODE,
                info="Basic Only: TF-IDF, BM25, Embedding. Basic + Extra: Hybrid, Query Refinement, Session History, MPNet, Dual/Four Hybrid, and REST API backend."
            )
            model_choice = gr.Dropdown(
                label="Retrieval / Hybrid Model",
                choices=MODEL_OPTIONS,
                value=get_default_model_for_execution_mode(BASIC_PLUS_EXTRA_MODE)
            )
            top_k = gr.Slider(label="Top K Results", minimum=1, maximum=20, step=1, value=10)
            use_query_refinement = gr.Checkbox(label="Use Query Refinement", value=False)
            use_search_suggestions = gr.Checkbox(
                label="Use Search Suggestions",
                value=False,
                info="Suggests related queries from the current Search Query before running search."
            )
            use_session_history = gr.Checkbox(
                label="Use Session History Query Weighting",
                value=False,
                info="Uses important terms from previous queries in the current session."
            )
            use_rest_api_backend = gr.Checkbox(
                label="Use REST API Backend (FastAPI)",
                value=False,
                info="When enabled, Gradio sends the search request to FastAPI instead of calling services directly."
            )

        with gr.Column(scale=1):
            gr.Markdown(
                """
                <div class="section-title-ui">2) User query</div>
                <div class="section-note-ui">اكتب الاستعلام ثم اضغط Search. النتائج ستظهر كبطاقات واضحة مع النص الأصلي من قاعدة البيانات.</div>
                """
            )
            query_input = gr.Textbox(
                label="Search Query",
                value="story of kohinoor diamond",
                lines=5,
                placeholder="Enter your search query here..."
            )
            search_button = gr.Button("Search", variant="primary", size="lg")
            clear_history_button = gr.Button("Clear Session History", variant="secondary")

            with gr.Accordion("Search Suggestions", open=False):
                gr.Markdown(
                    "تأخذ هذه الميزة النص مباشرة من مربع **Search Query**. "
                    "فعّل **Use Search Suggestions** ثم اضغط **Get Suggestions**."
                )
                suggestions_button = gr.Button("Get Suggestions", variant="secondary")
                suggestions_dropdown = gr.Dropdown(
                    label="Suggested Queries",
                    choices=[],
                    value=None,
                    interactive=True,
                )
                use_suggestion_button = gr.Button("Use Selected Suggestion", variant="secondary")
                suggestions_output = gr.Markdown(
                    value=(
                        "### Search Suggestions\n"
                        "اكتب الاستعلام داخل مربع **Search Query**، ثم اضغط **Get Suggestions**."
                    )
                )

            gr.Markdown(
                """
                **Quick demo queries:**  
                `story of kohinoor diamond` باستخدام Dual-Embedding-Hybrid  
                `what is the stock market` لاختبار duplicate metadata  
                `stor of kohinor diamnd` مع Query Refinement  
                فعّل `Use REST API Backend (FastAPI)` لاختبار SOA عبر REST API.
                """
            )

    with gr.Accordion("Session History", open=True):
        session_history_display = gr.Markdown(
            value=format_session_history([])
        )

    with gr.Accordion("Advanced Parameters", open=False):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### BM25 Parameters")
                bm25_k1 = gr.Slider(label="BM25 k1", minimum=0.5, maximum=3.0, step=0.1, value=1.5)
                bm25_b = gr.Slider(label="BM25 b", minimum=0.0, maximum=1.0, step=0.05, value=0.75)

            with gr.Column():
                gr.Markdown("### RRF / Hybrid Parameters")
                rrf_k = gr.Slider(label="RRF K", minimum=10, maximum=100, step=5, value=60)
                candidate_pool_size = gr.Slider(label="Candidate Pool Size", minimum=20, maximum=500, step=20, value=100)
                gr.Markdown(
                    """
                    Used by:
                    - Parallel Hybrid
                    - Dual-Embedding-Hybrid
                    - Four-Model-Hybrid
                    """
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

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Hybrid Fusion Weights")
                gr.Markdown(
                    """
                    These weights work like BM25 `k1` and `b`: they are controlled from the UI, not hard-coded.
                    Higher values give that retrieval source more influence in the final fusion score.
                    """
                )
                tfidf_weight = gr.Slider(label="TF-IDF Fusion Weight", minimum=0.0, maximum=3.0, step=0.1, value=0.5)
                bm25_weight = gr.Slider(label="BM25 Fusion Weight", minimum=0.0, maximum=3.0, step=0.1, value=0.7)
                embedding_weight = gr.Slider(label="Embedding Fusion Weight", minimum=0.0, maximum=3.0, step=0.1, value=2.0)

            with gr.Column():
                gr.Markdown("### Dual / Four Model Weights")
                minilm_weight = gr.Slider(label="MiniLM Fusion Weight", minimum=0.0, maximum=3.0, step=0.1, value=1.0)
                mpnet_weight = gr.Slider(label="MPNet Fusion Weight", minimum=0.0, maximum=3.0, step=0.1, value=1.0)
                gr.Markdown(
                    """
                    Suggested defaults are based on evaluation results:
                    - Lexical models receive lower weights.
                    - Embedding models receive higher weights because they achieved stronger MAP and nDCG.
                    """
                )

    with gr.Accordion("Topic Detection on Retrieved Results", open=False):
        gr.Markdown(
            """
            This extra feature analyzes the current retrieved results only.
            It runs after search and does not change ranking, scores, or retrieved documents.

            It uses unsupervised topic detection: it does not classify documents into fixed categories
            such as Food, Sports, or Economy. Instead, it extracts topics from the retrieved texts
            and suggests a readable topic label from the top terms.
            """
        )
        use_topic_detection = gr.Checkbox(
            label="Use Topic Detection",
            value=False,
            info="Analysis only: detects topics from retrieved raw_text after search."
        )
        with gr.Row():
            topic_count = gr.Slider(
                label="Number of Topics",
                minimum=2,
                maximum=6,
                step=1,
                value=3
            )
            topic_top_words = gr.Slider(
                label="Top Words per Topic",
                minimum=3,
                maximum=15,
                step=1,
                value=8
            )
        gr.Markdown(
            """
            **Connection with other extra features:**  
            Query Refinement and Session History prepare the query first, then the selected
            Vector/Hybrid retrieval model returns ranked results, and Topic Detection analyzes
            those retrieved results only.
            """
        )

    gr.Markdown("## Search Results")
    result_cards = gr.HTML(label="Result Cards")

    with gr.Accordion("Query Processing", open=False):
        query_output = gr.Markdown(label="Query Processing")

    with gr.Accordion("Search Summary", open=False):
        search_summary = gr.Markdown(label="Search Summary")

    with gr.Accordion("Topic Detection Output", open=False):
        topic_output = gr.Markdown(
            label="Topic Detection",
            value=(
                "### Topic Detection on Retrieved Results\n"
                "- Status: `OFF`\n"
                "- Role: `Analysis only; it does not modify ranking or scores.`"
            )
        )
        topic_chart = gr.Image(
            label="Topic Distribution Chart",
            interactive=False,
            height=360
        )

    with gr.Accordion("Table View", open=False):
        results_table = gr.Dataframe(label="Search Results Table", wrap=True, interactive=False)

    with gr.Accordion("Sample Queries", open=False):
        gr.Examples(
            examples=[
                ["story of kohinoor diamond", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 10, False, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["what is the stock market", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 10, False, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["how can I invest money in stocks", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, MPNET_MODEL, 10, False, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["best way to learn python", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, FOUR_MODEL, 10, False, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["how to invest in stock market", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 10, False, True, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["best apps", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 10, False, True, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["stor of kohinor diamnd", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 10, True, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["story of kohinoor diamond", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 10, False, False, True, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["what is information retrieval", "beir/quora/test", BASIC_ONLY_MODE, "TF-IDF", 10, False, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, False, 3, 8],
                ["story of kohinoor diamond", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 20, False, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, True, 3, 8],
                ["how to invest in stock market", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 20, False, True, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, True, 3, 8],
                ["stor of kohinor diamnd", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, RECOMMENDED_EXTRA_MODEL, 20, True, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, True, 3, 8],
                ["best way to learn python", "beir/quora/test", BASIC_PLUS_EXTRA_MODE, FOUR_MODEL, 20, True, False, False, 60, 100, "union", 1.5, 0.75, 0.5, 0.7, 2.0, 1.0, 1.0, True, 4, 8]
            ],
            inputs=[
                query_input,
                dataset_choice,
                execution_mode,
                model_choice,
                top_k,
                use_query_refinement,
                use_session_history,
                use_rest_api_backend,
                rrf_k,
                candidate_pool_size,
                serial_candidate_source,
                bm25_k1,
                bm25_b,
                tfidf_weight,
                bm25_weight,
                embedding_weight,
                minilm_weight,
                mpnet_weight,
                use_topic_detection,
                topic_count,
                topic_top_words
            ]
        )

    execution_mode.change(fn=update_model_choices, inputs=execution_mode, outputs=model_choice)

    clear_history_button.click(
        fn=clear_session_history,
        inputs=[],
        outputs=[session_history_state, session_history_display]
    )

    suggestions_button.click(
        fn=search_suggestions_interface,
        inputs=[query_input, use_search_suggestions, use_rest_api_backend],
        outputs=[suggestions_dropdown, suggestions_output]
    )

    use_suggestion_button.click(
        fn=apply_selected_suggestion,
        inputs=[suggestions_dropdown, query_input],
        outputs=query_input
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
            use_session_history,
            use_rest_api_backend,
            session_history_state,
            rrf_k,
            candidate_pool_size,
            serial_candidate_source,
            bm25_k1,
            bm25_b,
            tfidf_weight,
            bm25_weight,
            embedding_weight,
            minilm_weight,
            mpnet_weight,
            use_topic_detection,
            topic_count,
            topic_top_words
        ],
        outputs=[
            query_output,
            result_cards,
            results_table,
            search_summary,
            session_history_state,
            session_history_display,
            topic_output,
            topic_chart
        ]
    )
