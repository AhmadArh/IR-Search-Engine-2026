import json
from pathlib import Path

import gradio as gr

from ui.ui_core.config import DATASET_STATS_SUMMARY, TOP_TERMS_CHART, TOP_TERMS_CSV


def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt(value):
    if isinstance(value, float):
        return f"{value:,.4f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def build_dataset_stats_markdown():
    summary = load_json(DATASET_STATS_SUMMARY)
    if not summary:
        return "# Dataset Statistics\nDataset statistics file not found. Run `python scripts/reports/generate_dataset_statistics_report.py` first."

    dataset = summary.get("dataset", {})
    terms = summary.get("processed_terms_statistics", {})
    qrels = summary.get("qrels_statistics", {})
    raw_docs = summary.get("raw_document_length_statistics", {})
    processed_docs = summary.get("processed_document_length_statistics", {})

    return f"""
# Dataset Statistics

## Dataset Overview

- **Dataset name:** `{dataset.get('name', 'beir/quora/test')}`
- **Documents:** {fmt(dataset.get('documents_count', 'N/A'))}
- **Queries:** {fmt(dataset.get('queries_count', 'N/A'))}
- **Qrels:** {fmt(dataset.get('qrels_count', 'N/A'))}
- **Processed documents:** {fmt(dataset.get('processed_documents_count', 'N/A'))}
- **Processed queries:** {fmt(dataset.get('processed_queries_count', 'N/A'))}

## Text Statistics

- **Raw document average tokens:** {fmt(raw_docs.get('average_tokens', 'N/A'))}
- **Processed document average tokens:** {fmt(processed_docs.get('average_tokens', terms.get('average_processed_tokens_per_document', 'N/A')))}
- **Vocabulary size:** {fmt(terms.get('vocabulary_size', 'N/A'))}
- **Total processed tokens:** {fmt(terms.get('total_processed_tokens', 'N/A'))}

## Qrels Statistics

- **Relevant qrels:** {fmt(qrels.get('relevant_qrels_count', 'N/A'))}
- **Unique queries in qrels:** {fmt(qrels.get('unique_queries_in_qrels', 'N/A'))}
- **Unique documents in qrels:** {fmt(qrels.get('unique_documents_in_qrels', 'N/A'))}

## Output Files

- `reports/dataset_statistics/dataset_statistics_summary.json`
- `reports/dataset_statistics/top_terms_processed_documents.csv`
- `reports/dataset_statistics/top_terms_processed_documents_chart.png`
"""


def build_dataset_statistics_tab():
    gr.Markdown(build_dataset_stats_markdown())
    if TOP_TERMS_CHART.exists():
        gr.Image(value=str(TOP_TERMS_CHART), label="Top Terms in Processed Documents", show_label=True)
    else:
        gr.Markdown("Top terms chart not found. Run the dataset statistics report script first.")

    if TOP_TERMS_CSV.exists():
        gr.File(value=str(TOP_TERMS_CSV), label="Download Top Terms CSV")
