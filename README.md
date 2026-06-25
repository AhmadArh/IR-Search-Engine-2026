# IR Search Engine 2026

An academic Information Retrieval project built for **IR Project 2026**.
The system implements multiple retrieval models, hybrid retrieval methods, evaluation reports, and extra features through a Gradio user interface and optional FastAPI backend.

---

## Project Name

**IR Search Engine 2026**

Dataset used:

```text
beir/quora/test
```

The dataset contains documents, queries, and qrels, which makes it suitable for official Information Retrieval evaluation.

---

## Main Features

The project includes:

* Text preprocessing
* TF-IDF retrieval
* BM25 retrieval
* Embedding-based semantic retrieval using FAISS
* MPNet FAISS retrieval
* Hybrid retrieval using Reciprocal Rank Fusion
* Serial hybrid retrieval
* Dual-Embedding Hybrid retrieval
* Four-Model Hybrid retrieval
* Query refinement
* Search suggestions
* Session History Query Weighting / Personalization
* Topic Detection on retrieved results
* Evaluation using IR metrics
* Gradio web interface
* FastAPI REST backend

---

## Extra Features

### 1. Vector Store using FAISS

The system uses FAISS indexes to store document embeddings and retrieve semantically similar documents based on vector similarity.

Available models include:

```text
Embedding-FAISS
MPNet-FAISS
Dual-Embedding-Hybrid-RRF
Four-Model-Hybrid-RRF
```

---

### 2. Personalization using Session History

The system can use previous queries from the current session to improve short or generic follow-up queries.
This feature is controlled from the Gradio interface through:

```text
Use Session History Query Weighting
```

The service avoids topic drift by skipping session history when the new query is unrelated.

---

### 3. Topic Detection on Retrieved Results

Topic Detection is an analysis-only feature.
It runs after retrieval and does not change ranking, scores, or the retrieved documents.

It uses:

```text
TF-IDF + NMF Topic Modeling
```

Outputs include:

* Suggested topic labels
* Top terms per topic
* Topic share
* Example document IDs
* Topic distribution chart

---

## Project Structure

```text
IR_Project_2026/
│
├── api/
│   └── main.py
│
├── services/
│   ├── tfidf_search_service.py
│   ├── bm25_search_service.py
│   ├── embedding_search_service.py
│   ├── mpnet_embedding_search_service.py
│   ├── hybrid_search_service.py
│   ├── hybrid_three_model_search_service.py
│   ├── serial_hybrid_search_service.py
│   ├── dual_embedding_hybrid_search_service.py
│   ├── four_model_hybrid_search_service.py
│   ├── query_refinement_service.py
│   ├── search_suggestion_service.py
│   ├── session_history_service.py
│   ├── topic_detection_service.py
│   └── evaluation_service.py
│
├── ui/
│   ├── app.py
│   ├── pages/
│   │   ├── search_page.py
│   │   ├── evaluation_page.py
│   │   ├── dataset_statistics_page.py
│   │   └── architecture_page.py
│   └── ui_core/
│       ├── services.py
│       ├── api_client.py
│       ├── config.py
│       └── result_formatting.py
│
├── scripts/
│   ├── indexing/
│   ├── evaluation/
│   ├── reports/
│   └── search/
│
├── reports/
│   ├── evaluation/
│   ├── architecture/
│   └── dataset_statistics/
│
├── requirements.txt
├── main.py
└── README.md
```

---

## Important Note About Data and Models

The following folders are not uploaded to GitHub because of their large size:

```text
data/
models/
```

These folders must be provided separately and placed in the project root before running the full system.

Expected local structure:

```text
IR_Project_2026/
├── data/
│   └── ir_project.db
│
├── models/
│   └── saved indexes and model files
```

Without these folders, the code can be viewed, but the full search system may not run correctly.

---

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows PowerShell:

```bash
venv\Scripts\activate
```

Install requirements:

```bash
pip install -r requirements.txt
```

---

## Run the Gradio Interface

From the project root:

```bash
python ui/app.py
```

Then open:

```text
http://127.0.0.1:7860
```

---

## Run the FastAPI Backend

From the project root:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Recommended:

```text
Run without --reload to avoid loading models more than once.
```

---

## Evaluation

Evaluation results are stored in:

```text
reports/evaluation/
```

The main metrics used are:

* Precision@10
* Recall@10
* MAP@10 / AP@10
* MRR@10
* nDCG@10

The final comparison focuses mainly on:

```text
MAP@10
nDCG@10
```

Official full evaluation was performed on:

```text
10,000 test queries
```

---

## Best Model

According to the full evaluation results, the best model is:

```text
Dual-Embedding-Hybrid-RRF
```

It achieved the strongest MAP@10 and nDCG@10 among the evaluated models.

---

## Team Members

* Ahmad Rakan Hasan
* Shadi Mazen Hamza
* Owais Mohammad Ghiyath Al-Barsha
* Khaled Ziad Haj Othman
* Housam Abdul Karim Ruqia

---

## GitHub Repository

```text
https://github.com/AhmadArh/IR-Search-Engine-2026
```

---

## Notes

This repository contains the source code, reports, evaluation outputs, and UI files.
Large local data and saved model/index files are excluded from GitHub and should be shared separately.
