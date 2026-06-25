import sqlite3
import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


DB_PATH = Path("data/ir_project.db")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
TFIDF_MATRIX_PATH = MODELS_DIR / "tfidf_matrix.npz"
TFIDF_DOC_IDS_PATH = MODELS_DIR / "tfidf_doc_ids.joblib"
TFIDF_METADATA_PATH = REPORTS_DIR / "tfidf_metadata.json"

PROCESSING_VERSION = "v1_pos_aware_lemmatization"


def load_processed_documents():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    SELECT doc_id, processed_text, token_count
    FROM processed_documents
    WHERE processing_version = ?
    ORDER BY CAST(doc_id AS INTEGER)
    """, (PROCESSING_VERSION,))

    doc_ids = []
    documents = []
    empty_docs_count = 0
    total_tokens = 0

    for doc_id, processed_text, token_count in cursor.fetchall():
        doc_ids.append(doc_id)
        documents.append(processed_text)

        total_tokens += token_count

        if token_count == 0:
            empty_docs_count += 1

    conn.close()

    return doc_ids, documents, empty_docs_count, total_tokens


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    print("Loading processed documents from database...")

    doc_ids, documents, empty_docs_count, total_tokens = load_processed_documents()

    print("Documents loaded:", len(documents))
    print("Empty processed documents:", empty_docs_count)

    print("Building TF-IDF vectorizer...")

    vectorizer = TfidfVectorizer(
        lowercase=False,          # لأننا عملنا lowercase مسبقًا في preprocessing
        tokenizer=str.split,      # النص processed ومفصول بمسافات
        token_pattern=None,       # ضروري عند استخدام tokenizer مخصص
        max_features=100000,      # أعلى 100K term
        min_df=2,                 # تجاهل الكلمات التي تظهر في وثيقة واحدة فقط
        max_df=0.95,              # تجاهل الكلمات الشائعة جدًا
        use_idf=True,             # استخدام IDF
        sublinear_tf=True,        # تقليل تأثير التكرار الزائد للكلمة
        norm="l2",                # مهم لحساب cosine similarity
        dtype=np.float32
    )

    tfidf_matrix = vectorizer.fit_transform(documents)

    print("TF-IDF matrix shape:", tfidf_matrix.shape)
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    print("Saving TF-IDF files...")

    joblib.dump(vectorizer, TFIDF_VECTORIZER_PATH)
    save_npz(TFIDF_MATRIX_PATH, tfidf_matrix)
    joblib.dump(doc_ids, TFIDF_DOC_IDS_PATH)

    metadata = {
        "model": "TF-IDF / Vector Space Model",
        "processing_version": PROCESSING_VERSION,
        "documents_count": len(documents),
        "empty_processed_documents": empty_docs_count,
        "total_tokens": total_tokens,
        "average_document_length": total_tokens / len(documents),
        "matrix_shape": list(tfidf_matrix.shape),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "parameters": {
            "lowercase": False,
            "tokenizer": "str.split",
            "token_pattern": None,
            "max_features": 100000,
            "min_df": 2,
            "max_df": 0.95,
            "use_idf": True,
            "sublinear_tf": True,
            "norm": "l2",
            "dtype": "float32"
        },
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    with open(TFIDF_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print("TF-IDF index built successfully.")
    print("Saved files:")
    print("-", TFIDF_VECTORIZER_PATH)
    print("-", TFIDF_MATRIX_PATH)
    print("-", TFIDF_DOC_IDS_PATH)
    print("-", TFIDF_METADATA_PATH)


if __name__ == "__main__":
    main()