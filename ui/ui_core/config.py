from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_OPTIONS = [
    "beir/quora/test"
]

BASIC_ONLY_MODE = "Basic Requirements Only"
BASIC_PLUS_EXTRA_MODE = "Basic + Extra Features"

EXECUTION_MODE_OPTIONS = [
    BASIC_ONLY_MODE,
    BASIC_PLUS_EXTRA_MODE
]

BASIC_MODEL_OPTIONS = [
    "TF-IDF",
    "BM25",
    "Embedding-FAISS"
]

EXTRA_MODEL_OPTIONS = [
    "Parallel Hybrid-RRF-2 (TF-IDF + BM25)",
    "Parallel Hybrid-RRF-3 (TF-IDF + BM25 + Embedding)",
    "Serial Hybrid",

    # New extra semantic / hybrid models
    "MPNet-FAISS",
    "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)",
    "Four-Model-Hybrid-RRF (TF-IDF + BM25 + MiniLM + MPNet)",
]

MODEL_OPTIONS = BASIC_MODEL_OPTIONS + EXTRA_MODEL_OPTIONS

# Best model according to the full 10,000-query evaluation
DEFAULT_MODEL = "Dual-Embedding-Hybrid-RRF (MiniLM + MPNet)"

SERIAL_SOURCE_OPTIONS = [
    "bm25",
    "tfidf",
    "union"
]

RESULT_COLUMNS = [
    "Rank",
    "Doc ID",
    "Score",
    "RRF Score",
    "TF-IDF Rank",
    "BM25 Rank",
    "Embedding Rank",
    "MiniLM Rank",
    "MPNet Rank",
    "Candidate Source",
    "Appeared In",
    "Raw Text"
]

REPORTS_EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"
DATASET_STATISTICS_DIR = PROJECT_ROOT / "reports" / "dataset_statistics"

ALL_MODELS_SERIAL_CHART = REPORTS_EVALUATION_DIR / "all_models_with_serial_hybrid_metrics_chart.png"
ALL_MODELS_SERIAL_SUMMARY = REPORTS_EVALUATION_DIR / "all_models_with_serial_hybrid_summary.json"

EMBEDDING_SUMMARY = REPORTS_EVALUATION_DIR / "embedding_evaluation_summary.json"
SERIAL_SUMMARY = REPORTS_EVALUATION_DIR / "serial_hybrid_evaluation_summary.json"

QUERY_REFINEMENT_EMBEDDING_SUMMARY = REPORTS_EVALUATION_DIR / "query_refinement_embedding_evaluation_summary.json"
QUERY_REFINEMENT_WEIGHTED_HYBRID_SUMMARY = REPORTS_EVALUATION_DIR / "query_refinement_weighted_hybrid_evaluation_summary.json"

# New evaluation summaries
DUAL_EMBEDDING_HYBRID_SUMMARY = REPORTS_EVALUATION_DIR / "dual_embedding_hybrid_evaluation_summary.json"
DUAL_EMBEDDING_HYBRID_SUMMARY_10000 = REPORTS_EVALUATION_DIR / "dual_embedding_hybrid_evaluation_summary_10000.json"
FOUR_MODEL_HYBRID_SUMMARY = REPORTS_EVALUATION_DIR / "four_model_hybrid_evaluation_summary.json"
FOUR_MODEL_HYBRID_SUMMARY_500 = REPORTS_EVALUATION_DIR / "four_model_hybrid_evaluation_summary_500.json"
FOUR_MODEL_HYBRID_SUMMARY_W020_030_100_100_500 = (
    REPORTS_EVALUATION_DIR / "four_model_hybrid_evaluation_summary_w020_030_100_100_500.json"
)

DATASET_STATS_SUMMARY = DATASET_STATISTICS_DIR / "dataset_statistics_summary.json"
TOP_TERMS_CHART = DATASET_STATISTICS_DIR / "top_terms_processed_documents_chart.png"
TOP_TERMS_CSV = DATASET_STATISTICS_DIR / "top_terms_processed_documents.csv"
