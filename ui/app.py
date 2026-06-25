import os
import sys
import time
from pathlib import Path

# Force offline mode for Hugging Face / Transformers.
# This must be set before importing project modules that may load embedding models.
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from ui.pages.search_page import build_search_tab
from ui.pages.evaluation_page import build_evaluation_tab
from ui.pages.dataset_statistics_page import build_dataset_statistics_tab
from ui.pages.architecture_page import build_architecture_tab
from ui.ui_core.styles import CUSTOM_CSS
from ui.ui_core.services import warm_up_startup_models


def build_app():
    with gr.Blocks(title="IR Search Engine 2026") as demo:
        gr.HTML(
            """
            <div class="hero">
                <h1>🔎 Information Retrieval Search Engine 2026</h1>
                <p>
                    واجهة منظمة لاختبار البحث، عرض نتائج التقييم، إحصائيات البيانات، وشرح بنية النظام.
                </p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Search"):
                build_search_tab()

            with gr.Tab("Evaluation Results"):
                build_evaluation_tab()

            with gr.Tab("Dataset Statistics"):
                build_dataset_statistics_tab()

            with gr.Tab("System Architecture"):
                build_architecture_tab()

    return demo


if __name__ == "__main__":
    print("\nStarting offline model warm-up...")
    start_time = time.time()

    warmup_report = warm_up_startup_models()
    print(warmup_report)

    elapsed_time = time.time() - start_time
    print(f"Model warm-up finished in {elapsed_time:.2f} seconds.\n")

    app = build_app()
    app.queue()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
        ##auth=("ahmad", "1234"),
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS
    )
