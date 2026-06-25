import json
from pathlib import Path

import matplotlib.pyplot as plt


SUMMARY_PATH = Path("reports/evaluation/tfidf_bm25_evaluation_summary.json")
OUTPUT_PATH = Path("reports/evaluation/tfidf_bm25_metrics_chart.png")


def main():
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    models = summary["models"]

    metrics = [
        "precision@10",
        "recall@10",
        "ap@10",
        "mrr@10",
        "ndcg@10"
    ]

    tfidf_values = [models["TF-IDF"][metric] for metric in metrics]
    bm25_values = [models["BM25"][metric] for metric in metrics]

    x = range(len(metrics))
    width = 0.35

    plt.figure(figsize=(11, 6))

    plt.bar(
        [i - width / 2 for i in x],
        tfidf_values,
        width,
        label="TF-IDF"
    )

    plt.bar(
        [i + width / 2 for i in x],
        bm25_values,
        width,
        label="BM25"
    )

    plt.xticks(list(x), metrics)
    plt.ylabel("Score")
    plt.title("TF-IDF vs BM25 Offline Evaluation")
    plt.legend()

    for i, value in enumerate(tfidf_values):
        plt.text(i - width / 2, value, f"{value:.3f}", ha="center", va="bottom")

    for i, value in enumerate(bm25_values):
        plt.text(i + width / 2, value, f"{value:.3f}", ha="center", va="bottom")

    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.close()

    print("Chart saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()