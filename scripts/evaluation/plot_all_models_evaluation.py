import json
from pathlib import Path

import matplotlib.pyplot as plt


HYBRID_SUMMARY_PATH = Path(
    "reports/evaluation/cached_tfidf_bm25_hybrid_rrf_evaluation_summary.json"
)

EMBEDDING_SUMMARY_PATH = Path(
    "reports/evaluation/embedding_evaluation_summary.json"
)

OUTPUT_CHART_PATH = Path(
    "reports/evaluation/all_models_evaluation_metrics_chart.png"
)

OUTPUT_SUMMARY_PATH = Path(
    "reports/evaluation/all_models_evaluation_summary.json"
)


def main():
    with open(HYBRID_SUMMARY_PATH, "r", encoding="utf-8") as f:
        hybrid_summary = json.load(f)

    with open(EMBEDDING_SUMMARY_PATH, "r", encoding="utf-8") as f:
        embedding_summary = json.load(f)

    metrics = [
        "precision@10",
        "recall@10",
        "map@10",
        "mrr@10",
        "ndcg@10"
    ]

    models = {
        "TF-IDF": hybrid_summary["models"]["TF-IDF"],
        "BM25": hybrid_summary["models"]["BM25"],
        "Hybrid-RRF": hybrid_summary["models"]["Hybrid-RRF"],
        "Embedding-FAISS": embedding_summary["metrics"]
    }

    combined_summary = {
        "title": "All Models Offline Evaluation Comparison",
        "top_k": 10,
        "evaluated_queries_count": embedding_summary["evaluated_queries_count"],
        "models": models,
        "note": (
            "This comparison combines TF-IDF, BM25, Hybrid-RRF, and Embedding-FAISS "
            "evaluation results on the same 500-query evaluation setting."
        )
    }

    OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(combined_summary, f, indent=4, ensure_ascii=False)

    model_names = list(models.keys())

    x = list(range(len(metrics)))
    width = 0.20

    plt.figure(figsize=(14, 7))

    offsets = [
        -1.5 * width,
        -0.5 * width,
        0.5 * width,
        1.5 * width
    ]

    for model_index, model_name in enumerate(model_names):
        values = [
            models[model_name][metric]
            for metric in metrics
        ]

        positions = [
            i + offsets[model_index]
            for i in x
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
                fontsize=8
            )

    plt.xticks(x, metrics)
    plt.ylabel("Score")
    plt.title("TF-IDF vs BM25 vs Hybrid-RRF vs Embedding-FAISS Evaluation")
    plt.legend()

    plt.figtext(
        0.5,
        0.01,
        f"Evaluated queries: {combined_summary['evaluated_queries_count']} | Top K: 10",
        ha="center",
        fontsize=9
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    plt.savefig(OUTPUT_CHART_PATH, dpi=300)
    plt.close()

    print("All models evaluation chart saved to:")
    print(OUTPUT_CHART_PATH)

    print("\nCombined summary saved to:")
    print(OUTPUT_SUMMARY_PATH)


if __name__ == "__main__":
    main()