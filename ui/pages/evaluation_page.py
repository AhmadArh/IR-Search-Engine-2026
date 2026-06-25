import json
from pathlib import Path

import gradio as gr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

TFIDF_BM25_SUMMARY = EVALUATION_DIR / "tfidf_bm25_evaluation_summary.json"
DUAL_EMBEDDING_SUMMARY_10000 = EVALUATION_DIR / "dual_embedding_hybrid_evaluation_summary_10000.json"

WEIGHTED_HYBRID_SUMMARY_10000 = EVALUATION_DIR / "weighted_three_model_hybrid_evaluation_summary_10000.json"
SERIAL_BM25_EMBEDDING_SUMMARY_10000 = EVALUATION_DIR / "serial_bm25_embedding_evaluation_summary_10000.json"

ALL_MODELS_SERIAL_SUMMARY = EVALUATION_DIR / "all_models_with_serial_hybrid_summary.json"
WEIGHTED_HYBRID_SUMMARY = EVALUATION_DIR / "weighted_three_model_hybrid_evaluation_summary.json"
SERIAL_SUMMARY = EVALUATION_DIR / "serial_hybrid_evaluation_summary.json"
FOUR_MODEL_SUMMARY_500 = EVALUATION_DIR / "four_model_hybrid_evaluation_summary_w020_030_100_100_500.json"
QUERY_REFINEMENT_EMBEDDING_SUMMARY = EVALUATION_DIR / "query_refinement_embedding_evaluation_summary.json"
QUERY_REFINEMENT_WEIGHTED_HYBRID_SUMMARY = EVALUATION_DIR / "query_refinement_weighted_hybrid_evaluation_summary.json"

FULL_10000_REQUIRED_METRICS_CHART = EVALUATION_DIR / "full_10000_required_metrics_chart.png"
EXTENDED_ALL_MODELS_MAP_CHART = EVALUATION_DIR / "extended_all_models_map_chart.png"


def load_json(path: Path):
    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def metric_value(metrics, *keys):
    if not metrics:
        return None

    for key in keys:
        value = metrics.get(key)
        if value is not None:
            return value

    return None


def format_metric(value):
    if value is None:
        return "N/A"

    try:
        return f"{float(value):.4f}"
    except Exception:
        return str(value)


def metric_line(label, value):
    return f"- **{label}:** {format_metric(value)}"


def get_required_metric_values(metrics):
    """
    Some evaluation files use ap@10 while others use map@10.
    In this project AP@10 is displayed as MAP@10/AP@10 for ranked retrieval reporting.
    """

    return {
        "Precision@10": metric_value(metrics, "precision@10"),
        "Recall@10": metric_value(metrics, "recall@10"),
        "MAP@10 / AP@10": metric_value(metrics, "map@10", "ap@10"),
        "nDCG@10": metric_value(metrics, "ndcg@10"),
    }


def build_model_metrics_markdown(model_name, metrics):
    if not metrics:
        return f"### {model_name}\nMetrics file not available."

    required_metrics = get_required_metric_values(metrics)

    lines = [f"### {model_name}"]
    for label, value in required_metrics.items():
        lines.append(metric_line(label, value))

    f1 = metric_value(metrics, "f1@10")
    mrr = metric_value(metrics, "mrr@10")

    if f1 is not None:
        lines.append(metric_line("F1@10", f1))
    if mrr is not None:
        lines.append(metric_line("MRR@10", mrr))

    return "\n".join(lines)


def add_full_10000_rows_from_summary(
    rows,
    summary_path: Path,
    allowed_models=None,
    display_source_name: str = None
):
    """
    Add models from a summary file only if it was evaluated on 10,000 queries.

    allowed_models:
    - None means add all models in the summary.
    - A set/list means add only these model names.
    """

    summary = load_json(summary_path)

    if not summary:
        return

    if summary.get("evaluated_queries_count") != 10000:
        return

    source_name = display_source_name or summary_path.name
    allowed_models = set(allowed_models) if allowed_models is not None else None

    existing_models = {row["model"] for row in rows}

    for model_name, metrics in summary.get("models", {}).items():
        if allowed_models is not None and model_name not in allowed_models:
            continue

        # Avoid confusing duplicate rows such as TF-IDF and BM25 appearing twice
        # from different evaluation summary files.
        if model_name in existing_models:
            continue

        rows.append({
            "model": model_name,
            "queries": 10000,
            "source": source_name,
            "metrics": metrics,
        })

        existing_models.add(model_name)


def collect_full_10000_models():
    """
    Collect the official full 10,000-query evaluation rows without duplicates.

    The Weighted-Hybrid summary also contains internal baseline rows
    such as TF-IDF, BM25, and Embedding-FAISS. These are useful inside
    that experiment, but they should not duplicate the official full table.
    Therefore, from the weighted summary we add only the new hybrid rows.
    """

    rows = []

    # Official basic lexical models.
    add_full_10000_rows_from_summary(
        rows,
        TFIDF_BM25_SUMMARY,
        allowed_models={"TF-IDF", "BM25"}
    )

    # Official semantic and final dual-embedding models.
    add_full_10000_rows_from_summary(
        rows,
        DUAL_EMBEDDING_SUMMARY_10000,
        allowed_models={"MiniLM-FAISS", "MPNet-FAISS", "Dual-Embedding-Hybrid-RRF"}
    )

    # Official selected hybrid models evaluated on 10,000 queries.
    # Preferred file name.
    add_full_10000_rows_from_summary(
        rows,
        WEIGHTED_HYBRID_SUMMARY_10000,
        allowed_models={"Hybrid-RRF-2", "Weighted-Hybrid-RRF-3"}
    )

    # Fallback: if the full weighted result was saved without _10000,
    # read it only when evaluated_queries_count == 10000.
    if not any(row["model"] == "Weighted-Hybrid-RRF-3" for row in rows):
        add_full_10000_rows_from_summary(
            rows,
            WEIGHTED_HYBRID_SUMMARY,
            allowed_models={"Hybrid-RRF-2", "Weighted-Hybrid-RRF-3"},
            display_source_name=WEIGHTED_HYBRID_SUMMARY.name
        )

    # Optional: if Serial-BM25-Embedding is later evaluated on 10,000 queries,
    # it will be added automatically.
    add_full_10000_rows_from_summary(
        rows,
        SERIAL_BM25_EMBEDDING_SUMMARY_10000,
        allowed_models={"Serial-BM25-Embedding"}
    )

    return rows

def collect_extended_models():
    """
    Collect all available comparison models.

    Full 10,000-query evaluations are preferred when available.
    Extra/hybrid/query-refinement evaluations that were run on 500 queries are included
    as supplementary evidence and are clearly labeled by query count.
    """

    rows = []
    seen = set()

    for row in collect_full_10000_models():
        key = row["model"]
        rows.append(row)
        seen.add(key)

    supplementary_files = [
        ALL_MODELS_SERIAL_SUMMARY,
        WEIGHTED_HYBRID_SUMMARY,
        SERIAL_SUMMARY,
        FOUR_MODEL_SUMMARY_500,
        QUERY_REFINEMENT_EMBEDDING_SUMMARY,
        QUERY_REFINEMENT_WEIGHTED_HYBRID_SUMMARY,
    ]

    for summary_path in supplementary_files:
        summary = load_json(summary_path)
        if not summary:
            continue

        queries = summary.get("evaluated_queries_count", summary.get("max_queries", "N/A"))

        for model_name, metrics in summary.get("models", {}).items():
            key = model_name

            # Keep the 10,000-query version if it already exists.
            if key in seen:
                continue

            rows.append({
                "model": model_name,
                "queries": queries,
                "source": summary_path.name,
                "metrics": metrics,
            })
            seen.add(key)

    return rows


def get_best_by_metric(rows, metric_keys=("map@10", "ap@10")):
    best_row = None
    best_value = None

    for row in rows:
        value = metric_value(row.get("metrics", {}), *metric_keys)
        if value is None:
            continue

        try:
            numeric_value = float(value)
        except Exception:
            continue

        if best_value is None or numeric_value > best_value:
            best_value = numeric_value
            best_row = row

    return best_row, best_value


def build_full_10000_table_markdown(rows):
    if not rows:
        return "Full 10,000-query evaluation files were not found."

    lines = [
        "| Model | Precision@10 | Recall@10 | MAP@10 / AP@10 | nDCG@10 | Queries |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in rows:
        metrics = get_required_metric_values(row["metrics"])
        lines.append(
            "| "
            f"{row['model']} | "
            f"{format_metric(metrics['Precision@10'])} | "
            f"{format_metric(metrics['Recall@10'])} | "
            f"{format_metric(metrics['MAP@10 / AP@10'])} | "
            f"{format_metric(metrics['nDCG@10'])} | "
            f"{row['queries']} |"
        )

    return "\n".join(lines)


def build_extended_table_markdown(rows):
    if not rows:
        return "No evaluation summaries were found."

    sorted_rows = sorted(
        rows,
        key=lambda row: float(metric_value(row.get("metrics", {}), "map@10", "ap@10") or 0),
        reverse=True,
    )

    lines = [
        "| Rank | Model | MAP@10 / AP@10 | nDCG@10 | Precision@10 | Recall@10 | Queries | Source |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]

    for rank, row in enumerate(sorted_rows, start=1):
        metrics = get_required_metric_values(row["metrics"])
        lines.append(
            "| "
            f"{rank} | "
            f"{row['model']} | "
            f"{format_metric(metrics['MAP@10 / AP@10'])} | "
            f"{format_metric(metrics['nDCG@10'])} | "
            f"{format_metric(metrics['Precision@10'])} | "
            f"{format_metric(metrics['Recall@10'])} | "
            f"{row['queries']} | "
            f"`{row['source']}` |"
        )

    return "\n".join(lines)


def generate_full_10000_required_metrics_chart(rows, output_path: Path):
    if not rows:
        return False

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return False

    metric_labels = ["Precision@10", "Recall@10", "MAP@10 / AP@10", "nDCG@10"]
    model_names = [row["model"] for row in rows]
    values = []

    for row in rows:
        metrics = get_required_metric_values(row["metrics"])
        values.append([
            float(metrics["Precision@10"] or 0),
            float(metrics["Recall@10"] or 0),
            float(metrics["MAP@10 / AP@10"] or 0),
            float(metrics["nDCG@10"] or 0),
        ])

    values = np.array(values)

    x_positions = np.arange(len(model_names))
    bar_width = 0.18

    plt.figure(figsize=(14, 7))

    for index, metric_label in enumerate(metric_labels):
        plt.bar(
            x_positions + (index - 1.5) * bar_width,
            values[:, index],
            width=bar_width,
            label=metric_label,
        )

    plt.title("Full Evaluation on 10,000 Queries - Required IR Metrics")
    plt.xlabel("Retrieval model")
    plt.ylabel("Score")
    plt.xticks(x_positions, model_names, rotation=20, ha="right")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()

    return output_path.exists()


def generate_extended_all_models_map_chart(rows, output_path: Path):
    if not rows:
        return False

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    chart_rows = []

    for row in rows:
        value = metric_value(row.get("metrics", {}), "map@10", "ap@10")
        if value is None:
            continue

        try:
            numeric_value = float(value)
        except Exception:
            continue

        chart_rows.append({
            "label": f"{row['model']} ({row['queries']}q)",
            "value": numeric_value,
        })

    if not chart_rows:
        return False

    chart_rows = sorted(chart_rows, key=lambda item: item["value"], reverse=True)

    labels = [item["label"] for item in chart_rows]
    values = [item["value"] for item in chart_rows]

    height = max(7, len(chart_rows) * 0.45)

    plt.figure(figsize=(14, height))
    plt.barh(labels, values)
    plt.title("All Available Retrieval Models - MAP@10 / AP@10 Comparison")
    plt.xlabel("MAP@10 / AP@10")
    plt.ylabel("Model")
    plt.xlim(0, 1.0)
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()

    return output_path.exists()


def ensure_evaluation_charts():
    full_rows = collect_full_10000_models()
    extended_rows = collect_extended_models()

    generate_full_10000_required_metrics_chart(full_rows, FULL_10000_REQUIRED_METRICS_CHART)
    generate_extended_all_models_map_chart(extended_rows, EXTENDED_ALL_MODELS_MAP_CHART)


def build_evaluation_markdown():
    full_rows = collect_full_10000_models()
    extended_rows = collect_extended_models()

    best_full_row, best_full_value = get_best_by_metric(full_rows)
    best_extended_row, best_extended_value = get_best_by_metric(extended_rows)

    tfidf_bm25 = load_json(TFIDF_BM25_SUMMARY)
    dual_embedding = load_json(DUAL_EMBEDDING_SUMMARY_10000)

    parts = [
        "# Evaluation Results",
        "",
        "This tab summarizes the official offline evaluation results generated by the project scripts.",
        "The required IR metrics are **Precision@10**, **Recall@10**, **MAP@10 / AP@10**, and **nDCG@10**.",
        "",
        "## Important Evaluation Note",
        "- The screenshot-level general comparison can contain **500 evaluated queries** for some expensive hybrid experiments.",
        "- The project also contains **full 10,000-query evaluation files** for the main basic, semantic, and selected hybrid models.",
        "- Therefore, the final conclusion should be based primarily on the **10,000-query evaluation**, while the 500-query files are treated as supplementary comparisons for expensive extra features.",
        "",
    ]

    parts.append("## Official Full Evaluation on 10,000 Queries")
    parts.append("- **Dataset:** `beir/quora/test`")
    parts.append("- **Top K:** `10`")
    parts.append("- **Evaluated queries:** `10000`")
    if best_full_row:
        parts.append(
            f"- **Best model on full evaluation:** `{best_full_row['model']}` "
            f"with **MAP@10 / AP@10 = {best_full_value:.4f}**"
        )
    parts.append("")
    parts.append(build_full_10000_table_markdown(full_rows))
    parts.append("")
    parts.append("### Why some models are not duplicated")
    parts.append(
        "Some evaluation scripts, such as the weighted hybrid script, also output baseline rows like TF-IDF and BM25 for comparison. "
        "The page keeps only one official TF-IDF row and one official BM25 row to avoid duplicate baselines, then adds only the new hybrid rows from that experiment."
    )
    parts.append("")

    if tfidf_bm25 and "models" in tfidf_bm25:
        parts.append("## Before Extra Features - Basic Retrieval Models")
        parts.append("These results represent the core lexical retrieval baseline on the full dataset evaluation.")
        parts.append(build_model_metrics_markdown("TF-IDF", tfidf_bm25["models"].get("TF-IDF")))
        parts.append("")
        parts.append(build_model_metrics_markdown("BM25", tfidf_bm25["models"].get("BM25")))
        parts.append("")

    if dual_embedding and "models" in dual_embedding:
        parts.append("## After Extra Features - Dual Semantic Vector Retrieval")
        parts.append(
            "The best full-evaluation result comes from combining MiniLM and MPNet with RRF. "
            "This is treated as the strongest final model because it improves over the individual embedding models on the full 10,000-query evaluation."
        )
        for model_name in ["MiniLM-FAISS", "MPNet-FAISS", "Dual-Embedding-Hybrid-RRF"]:
            parts.append(build_model_metrics_markdown(model_name, dual_embedding["models"].get(model_name)))
            parts.append("")

    parts.append("## Extended All-Models Comparison")
    parts.append(
        "This section includes every available evaluation summary. "
        "Rows with `500` queries are supplementary experiments for expensive hybrid, query-refinement, and extra-feature variants."
    )
    if best_extended_row:
        parts.append(
            f"- **Best observed model across available summaries:** `{best_extended_row['model']}` "
            f"with **MAP@10 / AP@10 = {best_extended_value:.4f}** "
            f"on `{best_extended_row['queries']}` evaluated queries."
        )
    parts.append("")
    parts.append(build_extended_table_markdown(extended_rows))
    parts.append("")

    parts.append("## Final Interpretation")
    parts.append(
        "- On the full 10,000-query evaluation, **Dual-Embedding-Hybrid-RRF** is the best final model."
    )
    parts.append(
        "- **Weighted-Hybrid-RRF-3** was also evaluated on 10,000 queries. It improves over TF-IDF, BM25, and Hybrid-RRF-2, but it remains below the final Dual-Embedding model."
    )
    parts.append(
        "- In the 500-query general comparison, **Embedding-FAISS** can appear as the best observed model, but this is a smaller supplementary comparison."
    )
    parts.append(
        "- Query Refinement is mainly useful for noisy or misspelled user queries; on clean benchmark queries it may not improve MAP because benchmark queries are already normalized."
    )

    if not full_rows and not extended_rows:
        parts.append("")
        parts.append("No evaluation summary files were found under `reports/evaluation`. Run the evaluation scripts first.")

    return "\n".join(parts)


def build_evaluation_tab():
    ensure_evaluation_charts()

    gr.Markdown(build_evaluation_markdown())

    if FULL_10000_REQUIRED_METRICS_CHART.exists():
        gr.Image(
            value=str(FULL_10000_REQUIRED_METRICS_CHART),
            label="Full 10,000-Query Required Metrics Chart",
            show_label=True,
        )
    else:
        gr.Markdown("Full 10,000-query chart could not be generated.")

    if EXTENDED_ALL_MODELS_MAP_CHART.exists():
        gr.Image(
            value=str(EXTENDED_ALL_MODELS_MAP_CHART),
            label="Extended All Models MAP/AP Chart",
            show_label=True,
        )
    else:
        gr.Markdown("Extended all-models MAP/AP chart could not be generated.")
