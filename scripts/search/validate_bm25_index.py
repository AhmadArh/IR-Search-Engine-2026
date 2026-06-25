import json
from pathlib import Path

import joblib


BM25_INDEX_PATH = Path("models/bm25/index.joblib")
BM25_DOC_IDS_PATH = Path("models/bm25/doc_ids.joblib")
OUTPUT_PATH = Path("reports/search_tests/bm25_validation_report.json")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading BM25 files...")

    bm25 = joblib.load(BM25_INDEX_PATH)
    doc_ids = joblib.load(BM25_DOC_IDS_PATH)

    doc_ids_count = len(doc_ids)
    corpus_size = bm25.corpus_size
    average_document_length = bm25.avgdl

    is_valid = doc_ids_count == corpus_size

    report = {
        "model": "BM25",
        "bm25_index_exists": BM25_INDEX_PATH.exists(),
        "doc_ids_exists": BM25_DOC_IDS_PATH.exists(),
        "doc_ids_count": doc_ids_count,
        "bm25_corpus_size": corpus_size,
        "average_document_length": average_document_length,
        "doc_ids_match_corpus_size": is_valid,
        "is_valid": is_valid,
        "sample_doc_ids": doc_ids[:10]
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("Validation report saved to:", OUTPUT_PATH)
    print(json.dumps(report, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()