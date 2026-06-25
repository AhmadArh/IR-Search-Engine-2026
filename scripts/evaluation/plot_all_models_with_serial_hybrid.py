
import json
from pathlib import Path

import matplotlib.pyplot as plt


REPORTS_DIR = Path("reports/evaluation")

CACHED_HYBRID_SUMMARY_PATH = REPORTS_DIR / "cached_tfidf_bm25_hybrid_rrf_evaluation_summary.json"
EMBEDDING_SUMMARY_PATH = REPORTS_DIR / "embedding_evaluation_summary.json"
THREE_MODEL_SUMMARY_PATH = REPORTS_DIR / "three_model_hybrid_evaluation_summary.json"
WEIGHTED_SUMMARY_PATH = REPORTS_DIR / "weighted_three_model_hybrid_evaluation_summary.json"
SERIAL_SUMMARY_PATH = REPORTS_DIR / "serial_hybrid_evaluation_summary.json"

OUTPUT_CHART_PATH = REPORTS_DIR / "all_models_with_serial_hybrid_metrics_chart.png"
OUTPUT_SUMMARY_PATH = REPORTS_DIR / "all_models_with_serial_hybrid_summary.json"


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_metrics(models, metrics):
    missing_items = []

    for model_name, model_metrics in models.items():
        for metric in metrics:
            if metric not in model_metrics:
                missing_items.append((model_name, metric))

    if missing_items:
        message_lines = [
            "Some metrics are missing from the evaluation summaries.",
            "",
            "Missing metrics:"
        ]

        for model_name, metric in missing_items:
            message_lines.append(f"- {model_name}: {metric}")

        raise KeyError("\n".join(message_lines))


def main():
    print("Loading evaluation summary files...")

    cached_hybrid_summary = load_json(CACHED_HYBRID_SUMMARY_PATH)
    embedding_summary = load_json(EMBEDDING_SUMMARY_PATH)
    three_model_summary = load_json(THREE_MODEL_SUMMARY_PATH)
    weighted_summary = load_json(WEIGHTED_SUMMARY_PATH)
    serial_summary = load_json(SERIAL_SUMMARY_PATH)

    metrics = [
        "precision@10",
        "recall@10",
        "f1@10",
        "map@10",
        "mrr@10",
        "ndcg@10"
    ]

    models = {
        "TF-IDF": cached_hybrid_summary["models"]["TF-IDF"],
        "BM25": cached_hybrid_summary["models"]["BM25"],
        "Hybrid-RRF-2": cached_hybrid_summary["models"]["Hybrid-RRF"],
        "Hybrid-RRF-3": three_model_summary["models"]["Hybrid-RRF-3"],
        "Weighted-Hybrid-RRF-3": weighted_summary["models"]["Weighted-Hybrid-RRF-3"],
        "Serial-BM25-Embedding": serial_summary["models"]["Serial-BM25-Embedding"],
        "Serial-TFIDF-Embedding": serial_summary["models"]["Serial-TFIDF-Embedding"],
        "Serial-Union-Embedding": serial_summary["models"]["Serial-Union-Embedding"],
        "Embedding-FAISS": embedding_summary["metrics"]
    }

    validate_metrics(models, metrics)

    combined_summary = {
        "title": "All Models Evaluation Comparison with Parallel and Serial Hybrid",
        "top_k": 10,
        "evaluated_queries_count": weighted_summary["evaluated_queries_count"],
        "metrics": metrics,
        "models": models,
        "best_model_observed": "Embedding-FAISS",
        "best_parallel_hybrid_observed": "Weighted-Hybrid-RRF-3",
        "best_serial_hybrid_observed": serial_summary["best_model_by_map"],
        "note": (
            "This comparison includes TF-IDF, BM25, two-model Parallel Hybrid-RRF, "
            "three-model Parallel Hybrid-RRF, Weighted Parallel Hybrid-RRF, "
            "Serial Hybrid retrieval variants, and Embedding-FAISS. "
            "Parallel Hybrid combines independently retrieved ranked lists using RRF. "
            "Serial Hybrid first generates lexical candidates using TF-IDF, BM25, or their union, "
            "then re-ranks candidates using Embedding similarity."
        )
    }

    OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(combined_summary, f, indent=4, ensure_ascii=False)

    model_names = list(models.keys())
    x_positions = list(range(len(metrics)))

    number_of_models = len(model_names)
    width = min(0.8 / number_of_models, 0.09)

    offsets = [
        (index - (number_of_models - 1) / 2) * width
        for index in range(number_of_models)
    ]

    plt.figure(figsize=(22, 10))

    for model_index, model_name in enumerate(model_names):
        values = [
            models[model_name][metric]
            for metric in metrics
        ]

        positions = [
            x + offsets[model_index]
            for x in x_positions
        ]

        plt.bar(
            positions,
            values,
            width,
            label=model_name
        )

        for position, value in zip(positions, values):
            plt.text(
                position,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90
            )

    plt.xticks(x_positions, metrics)
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.title("All Retrieval Models Evaluation Comparison")

    plt.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.33),
        ncol=3
    )

    plt.figtext(
        0.5,
        0.01,
        (
            f"Evaluated queries: {combined_summary['evaluated_queries_count']} | "
            "Top K: 10 | Best overall: Embedding-FAISS | "
            f"Best serial hybrid: {combined_summary['best_serial_hybrid_observed']} | "
            "Best parallel hybrid: Weighted-Hybrid-RRF-3"
        ),
        ha="center",
        fontsize=9
    )

    plt.tight_layout(rect=[0, 0.12, 1, 1])
    plt.savefig(OUTPUT_CHART_PATH, dpi=300)
    plt.close()

    print("\nAll models with serial hybrid chart saved to:")
    print(OUTPUT_CHART_PATH)

    print("\nCombined summary saved to:")
    print(OUTPUT_SUMMARY_PATH)


if __name__ == "__main__":
    main()

