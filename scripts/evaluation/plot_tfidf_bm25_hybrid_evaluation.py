import json
from pathlib import Path

import matplotlib.pyplot as plt


SUMMARY_PATH = Path("reports/evaluation/tfidf_bm25_hybrid_rrf_evaluation_summary.json")
OUTPUT_PATH = Path("reports/evaluation/tfidf_bm25_hybrid_rrf_metrics_chart.png")


def main():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    models = summary["models"]

    metrics = [
        "precision@10",
        "recall@10",
        "map@10",
        "mrr@10",
        "ndcg@10"
    ]

    model_names = [
        "TF-IDF",
        "BM25",
        "Hybrid-RRF"
    ]

    values = {
        model_name: [
            models[model_name][metric]
            for metric in metrics
        ]
        for model_name in model_names
    }

    x = range(len(metrics))
    width = 0.25

    plt.figure(figsize=(12, 6))

    plt.bar(
        [i - width for i in x],
        values["TF-IDF"],
        width,
        label="TF-IDF"
    )

    plt.bar(
        list(x),
        values["BM25"],
        width,
        label="BM25"
    )

    plt.bar(
        [i + width for i in x],
        values["Hybrid-RRF"],
        width,
        label="Hybrid-RRF"
    )

    plt.xticks(list(x), metrics)
    plt.ylabel("Score")
    plt.title("TF-IDF vs BM25 vs Hybrid-RRF Offline Evaluation")
    plt.legend()

    for i, value in enumerate(values["TF-IDF"]):
        plt.text(i - width, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    for i, value in enumerate(values["BM25"]):
        plt.text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    for i, value in enumerate(values["Hybrid-RRF"]):
        plt.text(i + width, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    evaluated_queries = summary.get("evaluated_queries_count", "")
    rrf_k = summary.get("rrf_k", "")
    candidate_pool_size = summary.get("candidate_pool_size", "")

    plt.figtext(
        0.5,
        0.01,
        f"Evaluated queries: {evaluated_queries} | RRF k: {rrf_k} | Candidate pool size: {candidate_pool_size}",
        ha="center",
        fontsize=9
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.close()

    print("Hybrid evaluation chart saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()