from pathlib import Path

import gradio as gr


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARCHITECTURE_DIR = PROJECT_ROOT / "reports" / "architecture"
DIAGRAM_PATH = ARCHITECTURE_DIR / "soa_architecture_diagram.png"
DESCRIPTION_PATH = ARCHITECTURE_DIR / "soa_architecture_description.md"


def read_architecture_description():
    if not DESCRIPTION_PATH.exists():
        return (
            "### Architecture Description Not Found\n\n"
            "The architecture description file was not found.\n\n"
            "Run this command first:\n\n"
            "```powershell\n"
            "python scripts/reports/generate_architecture_diagram.py\n"
            "```"
        )

    return DESCRIPTION_PATH.read_text(encoding="utf-8")


def build_architecture_tab():

    gr.Markdown(
        """
        # System Architecture

        This page presents the Service-Oriented Architecture (SOA) design of the Information Retrieval System.
        The system is divided into independent services for preprocessing, indexing, retrieval, ranking,
        evaluation, query refinement, REST API communication, and user interface interaction.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown(
                """
                ### SOA Layers

                - **Presentation Layer:** Gradio Web UI  
                - **API Gateway Layer:** FastAPI REST API for optional backend execution  
                - **Query Layer:** Query Processing, Query Refinement, Search Suggestions, and Session History  
                - **Retrieval Layer:** TF-IDF, BM25, Embedding, Parallel Hybrid, Weighted Hybrid, and Serial Hybrid  
                - **Storage Layer:** SQLite Database, saved model/index files, FAISS vector indexes, and retrieval cache  
                - **Evaluation Layer:** Precision@10, Recall@10, MAP@10, nDCG@10, F1@10, MRR@10  
                """
            )

        with gr.Column(scale=1):
            gr.Markdown(
                """
                ### Key Design Goals

                - Clear separation of responsibilities  
                - Maintainability and reusability  
                - Loose coupling between UI, API, and retrieval logic  
                - Support for both direct local execution and FastAPI REST execution  
                - Offline execution using saved indexes, local models, and local database files  
                - Faster first-query response using startup warm-up and `lru_cache`  
                """
            )

    gr.Markdown("## SOA Architecture Diagram")

    if DIAGRAM_PATH.exists():
        gr.Image(
            value=str(DIAGRAM_PATH),
            label="SOA Architecture Diagram",
            show_label=True,
            interactive=False,
            height=650
        )
    else:
        gr.Markdown(
            """
            ⚠️ **Architecture diagram was not found.**

            Please run:

            ```powershell
            python scripts/reports/generate_architecture_diagram.py
            ```
            """
        )

    with gr.Accordion("Architecture Description", open=False):
        gr.Markdown(read_architecture_description())

    with gr.Accordion("Communication Between Services", open=False):
        gr.Markdown(
            """
            ## Communication Between Services

            The current implementation supports two communication modes:

            1. **Direct Python Service Calls:**  
               In the default local mode, the Gradio UI calls backend Python service classes directly.
               This keeps the system lightweight, fast, and suitable for offline local demonstration.

            2. **FastAPI REST API Gateway:**  
               When the user enables **Use REST API Backend (FastAPI)** from the interface, the Gradio UI sends
               the search request to the FastAPI REST API. The API then calls the same backend services used by
               the direct mode.

            This design preserves the SOA principle because each part of the system has a clear responsibility:
            the UI handles interaction, the API acts as a gateway, and retrieval services handle searching,
            ranking, evaluation, and query refinement.
            """
        )

    with gr.Accordion("Performance and Offline Execution", open=False):
        gr.Markdown(
            """
            ## Performance and Offline Execution

            The system is designed to avoid training or rebuilding indexes during user search time.

            - TF-IDF, BM25, FAISS, and hybrid indexes are built before execution and stored under `models/`.
            - SQLite stores raw documents, queries, qrels, processed text, and retrieval cache.
            - At startup, selected services are warmed up and loaded into memory using `lru_cache`.
            - The warm-up step improves first-query latency without changing retrieval results.
            - Offline environment variables such as `TRANSFORMERS_OFFLINE=1` and `HF_HUB_OFFLINE=1`
              are used to prevent online downloads during execution.
            """
        )

    with gr.Accordion("Architecture Files", open=False):
        gr.Markdown(
            f"""
            The architecture files are stored in:

            ```text
            {ARCHITECTURE_DIR}
            ```

            Expected files:

            ```text
            soa_architecture_diagram.png
            soa_architecture_description.md
            ```
            """
        )

        if DIAGRAM_PATH.exists():
            gr.File(
                value=str(DIAGRAM_PATH),
                label="Download Architecture Diagram"
            )

        if DESCRIPTION_PATH.exists():
            gr.File(
                value=str(DESCRIPTION_PATH),
                label="Download Architecture Description"
            )
