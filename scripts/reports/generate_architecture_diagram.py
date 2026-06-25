
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT_DIR = Path("reports/architecture")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DIAGRAM_PATH = OUTPUT_DIR / "soa_architecture_diagram.png"
DESCRIPTION_PATH = OUTPUT_DIR / "soa_architecture_description.md"


def draw_box(ax, x, y, w, h, text, fontsize=9):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.03,rounding_size=0.04",
        linewidth=1.5,
        edgecolor="black",
        facecolor="white"
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True
    )


def draw_arrow(ax, start, end):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="->",
        mutation_scale=14,
        linewidth=1.4,
        color="black"
    )
    ax.add_patch(arrow)


def generate_diagram():
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 11)
    ax.axis("off")

    ax.text(
        9,
        10.5,
        "Information Retrieval System - SOA Architecture",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold"
    )

    ax.text(
        9,
        10.1,
        "Gradio UI Gateway calls independent Python services. Each service loads its own models/indexes and fetches raw_text from SQLite by doc_id.",
        ha="center",
        va="center",
        fontsize=10
    )

    # UI layer
    draw_box(
        ax,
        6.4,
        8.9,
        5.2,
        0.9,
        "Presentation Layer\nGradio Web UI\nSearch | Evaluation | Dataset Statistics | Architecture",
        fontsize=10
    )

    # Query flow
    draw_box(ax, 1.0, 7.4, 3.2, 0.9, "User Query\nDataset Selection\nExecution Mode", fontsize=9)
    draw_box(ax, 5.0, 7.4, 3.2, 0.9, "Query Refinement Service\nCorrection | Normalization | Expansion", fontsize=9)
    draw_box(ax, 9.2, 7.4, 3.2, 0.9, "Preprocessing Service\nTokenization | Stopwords | Lemmatization", fontsize=9)
    draw_box(ax, 13.4, 7.4, 3.2, 0.9, "Query Representation\nTF-IDF | BM25 Tokens | Embedding", fontsize=9)

    draw_arrow(ax, (4.2, 7.85), (5.0, 7.85))
    draw_arrow(ax, (8.2, 7.85), (9.2, 7.85))
    draw_arrow(ax, (12.4, 7.85), (13.4, 7.85))

    draw_arrow(ax, (9.0, 8.9), (2.6, 8.3))
    draw_arrow(ax, (9.0, 8.9), (6.6, 8.3))
    draw_arrow(ax, (9.0, 8.9), (10.8, 8.3))
    draw_arrow(ax, (9.0, 8.9), (15.0, 8.3))

    # Retrieval services
    draw_box(ax, 0.8, 5.5, 3.1, 1.0, "TF-IDF Search Service\nVSM + Cosine Similarity", fontsize=9)
    draw_box(ax, 4.3, 5.5, 3.1, 1.0, "BM25 Search Service\nProbabilistic Ranking\nk1 / b Controls", fontsize=9)
    draw_box(ax, 7.8, 5.5, 3.1, 1.0, "Embedding Search Service\nMiniLM + FAISS\nCosine Similarity", fontsize=9)
    draw_box(ax, 11.3, 5.5, 3.1, 1.0, "Parallel Hybrid Service\nRRF / Weighted RRF\nFusion Ranking", fontsize=9)
    draw_box(ax, 14.8, 5.5, 2.7, 1.0, "Serial Hybrid Service\nLexical Candidates\nEmbedding Re-ranking", fontsize=9)

    draw_arrow(ax, (15.0, 7.4), (2.4, 6.5))
    draw_arrow(ax, (15.0, 7.4), (5.8, 6.5))
    draw_arrow(ax, (15.0, 7.4), (9.3, 6.5))
    draw_arrow(ax, (15.0, 7.4), (12.8, 6.5))
    draw_arrow(ax, (15.0, 7.4), (16.1, 6.5))

    # Models / indexes
    draw_box(ax, 0.8, 3.8, 3.1, 0.9, "TF-IDF Index Files\nvectorizer.joblib\nmatrix.npz\ndoc_ids.joblib", fontsize=8)
    draw_box(ax, 4.3, 3.8, 3.1, 0.9, "BM25 Index Files\nindex.joblib\ndoc_ids.joblib", fontsize=8)
    draw_box(ax, 7.8, 3.8, 3.1, 0.9, "Embedding / FAISS Files\nfaiss.index\nembeddings.dat\ndoc_ids.joblib", fontsize=8)
    draw_box(ax, 11.3, 3.8, 3.1, 0.9, "Inverted Index\nterm -> postings\nBoolean Search\nExplainability", fontsize=8)
    draw_box(ax, 14.8, 3.8, 2.7, 0.9, "Retrieval Cache\nSQLite cache\nEvaluation Acceleration", fontsize=8)

    draw_arrow(ax, (2.35, 5.5), (2.35, 4.7))
    draw_arrow(ax, (5.85, 5.5), (5.85, 4.7))
    draw_arrow(ax, (9.35, 5.5), (9.35, 4.7))
    draw_arrow(ax, (12.85, 5.5), (12.85, 4.7))
    draw_arrow(ax, (16.15, 5.5), (16.15, 4.7))

    # Database + ranking + evaluation
    draw_box(
        ax,
        1.0,
        1.8,
        4.5,
        1.0,
        "SQLite Database\nraw documents | queries | qrels | processed text\nFinal display fetches documents.raw_text by doc_id",
        fontsize=9
    )

    draw_box(
        ax,
        6.7,
        1.8,
        4.5,
        1.0,
        "Ranking & Evaluation Service\nPrecision@10 | Recall@10 | F1@10\nMAP@10 | MRR@10 | nDCG@10",
        fontsize=9
    )

    draw_box(
        ax,
        12.4,
        1.8,
        4.5,
        1.0,
        "Reports & Visualizations\nEvaluation charts\nDataset statistics\nArchitecture diagram",
        fontsize=9
    )

    draw_arrow(ax, (2.35, 3.8), (3.2, 2.8))
    draw_arrow(ax, (5.85, 3.8), (4.2, 2.8))
    draw_arrow(ax, (9.35, 3.8), (8.9, 2.8))
    draw_arrow(ax, (12.85, 3.8), (9.5, 2.8))
    draw_arrow(ax, (16.15, 3.8), (14.6, 2.8))

    draw_arrow(ax, (5.5, 2.3), (6.7, 2.3))
    draw_arrow(ax, (11.2, 2.3), (12.4, 2.3))

    # Return results to UI
    draw_box(
        ax,
        6.4,
        0.4,
        5.2,
        0.8,
        "Final Ranked Results\nDoc ID | Score | Ranks | Raw Text | Explanation",
        fontsize=10
    )

    draw_arrow(ax, (8.95, 1.8), (8.95, 1.2))
    draw_arrow(ax, (8.95, 1.2), (8.95, 0.4))

    plt.tight_layout()
    plt.savefig(DIAGRAM_PATH, dpi=300, bbox_inches="tight")
    plt.close()


def generate_description():
    description = """# SOA Architecture Description

## Overview

The Information Retrieval System was designed using a service-oriented structure. The system is divided into independent services, where each service is responsible for a specific task such as preprocessing, indexing, retrieval, ranking, evaluation, query refinement, and user interface interaction.

## Main Services

### 1. Presentation Layer / UI Gateway

The Gradio Web UI acts as the presentation layer and API Gateway-like entry point. It receives the user query, dataset selection, execution mode, model choice, and search parameters from the user. The UI does not implement retrieval logic directly; instead, it calls the appropriate backend service.

### 2. Preprocessing Service

The preprocessing service applies the same preprocessing pipeline to documents and queries, including normalization, tokenization, stopword removal, and lemmatization. This ensures compatibility between query representation and document representation.

### 3. Indexing Services

Several indexes were created depending on the representation model:

- TF-IDF index for Vector Space Model search.
- BM25 index for probabilistic retrieval.
- FAISS embedding index for semantic retrieval.
- Explicit inverted index for fast term lookup, Boolean search, candidate generation, and explainability.

### 4. Retrieval Services

The retrieval layer contains multiple independent services:

- TF-IDF Search Service.
- BM25 Search Service.
- Embedding Search Service.
- Parallel Hybrid Search Service.
- Weighted Hybrid Search Service.
- Serial Hybrid Search Service.
- Inverted Index Search Service.

Each service loads its own saved model or index and returns ranked document IDs with scores.

### 5. Query Refinement Service

The Query Refinement Service improves noisy user queries using normalization, spelling correction, preprocessing, and manual expansion. It is optional from the UI and can be enabled or disabled before search execution.

### 6. Ranking and Evaluation Service

The Evaluation Service computes standard IR metrics such as Precision@10, Recall@10, F1@10, MAP@10, MRR@10, and nDCG@10. These metrics were used to compare the system before and after applying extra features.

### 7. Database Layer

SQLite is used to store the original raw documents, queries, qrels, processed documents, processed queries, and retrieval cache. The final displayed result always fetches the original raw document text from the database by doc_id, which satisfies the project requirement.

## Communication Between Services

The current implementation uses in-process Python service calls. The Gradio UI calls Python service classes directly. This approach keeps the system lightweight and suitable for local demonstration, while still preserving clear separation of responsibilities. The architecture can later be extended to REST APIs using FastAPI if deployment as distributed services is required.

## SOA Benefits

The architecture improves:

- Clean Architecture: Each service has a clear responsibility.
- Maintainability: Services can be modified independently.
- Reusability: Retrieval and evaluation services can be reused by scripts, tests, and the UI.
- Loose Coupling: The UI depends on service interfaces instead of implementing retrieval logic.
- Scalability: The system can later move heavy services, such as embedding search or evaluation, to separate APIs or machines.

## Arabic Summary

تم تصميم النظام وفق بنية خدمية Service-Oriented Architecture حيث تم تقسيم المشروع إلى خدمات مستقلة مثل خدمة المعالجة المسبقة، خدمة الفهرسة، خدمات البحث والاسترجاع، خدمة تحسين الاستعلامات، خدمة التقييم، وخدمة الواجهة. تقوم واجهة Gradio باستقبال استعلام المستخدم واختيار النموذج والمعاملات ثم تستدعي الخدمة المناسبة. كل خدمة مسؤولة عن مهمة محددة وتقوم بتحميل النموذج أو الفهرس الخاص بها. كما يتم جلب النص الأصلي raw_text من قاعدة بيانات SQLite باستخدام doc_id عند عرض النتائج النهائية.
"""

    with open(DESCRIPTION_PATH, "w", encoding="utf-8") as f:
        f.write(description)


def main():
    print("Generating SOA architecture diagram...")
    generate_diagram()

    print("Generating SOA architecture description...")
    generate_description()

    print("\nArchitecture files generated successfully.")
    print("-", DIAGRAM_PATH)
    print("-", DESCRIPTION_PATH)


if __name__ == "__main__":
    main()

