import json
from pathlib import Path

import joblib
from scipy.sparse import load_npz


MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports/search_tests")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MATRIX_PATH = MODELS_DIR / "tfidf_matrix.npz"
DOC_IDS_PATH = MODELS_DIR / "tfidf_doc_ids.joblib"

OUTPUT_PATH = REPORTS_DIR / "tfidf_validation_report.json"


def main():
    print("Loading TF-IDF files...")

    vectorizer = joblib.load(VECTORIZER_PATH)
    matrix = load_npz(MATRIX_PATH)
    doc_ids = joblib.load(DOC_IDS_PATH)

    vocabulary_size = len(vectorizer.vocabulary_)
    matrix_rows, matrix_cols = matrix.shape
    doc_ids_count = len(doc_ids)

    is_valid = (
        matrix_rows == doc_ids_count
        and matrix_cols == vocabulary_size
    )

    report = {
        "model": "TF-IDF",
        "vectorizer_exists": VECTORIZER_PATH.exists(),
        "matrix_exists": MATRIX_PATH.exists(),
        "doc_ids_exists": DOC_IDS_PATH.exists(),
        "matrix_shape": [matrix_rows, matrix_cols],
        "doc_ids_count": doc_ids_count,
        "vocabulary_size": vocabulary_size,
        "matrix_rows_match_doc_ids": matrix_rows == doc_ids_count,
        "matrix_columns_match_vocabulary": matrix_cols == vocabulary_size,
        "is_valid": is_valid,
        "sample_doc_ids": doc_ids[:10]
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("Validation report saved to:", OUTPUT_PATH)
    print(json.dumps(report, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()