import sqlite3
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz

from services.preprocessing_service import PreprocessingService


class TfidfSearchService:
    def __init__(
        self,
        db_path: str = "data/ir_project.db",
        models_dir: str = "models"
    ):
        self.db_path = Path(db_path)
        self.models_dir = Path(models_dir)

        self.vectorizer_path = self.models_dir / "tfidf_vectorizer.joblib"
        self.matrix_path = self.models_dir / "tfidf_matrix.npz"
        self.doc_ids_path = self.models_dir / "tfidf_doc_ids.joblib"

        self.preprocessor = PreprocessingService(use_stemming=False)

        self.vectorizer = None
        self.tfidf_matrix = None
        self.doc_ids = None

        self.load_model()

    def load_model(self):
        print("Loading TF-IDF model files...")

        self.vectorizer = joblib.load(self.vectorizer_path)
        self.tfidf_matrix = load_npz(self.matrix_path)
        self.doc_ids = joblib.load(self.doc_ids_path)

        print("TF-IDF model loaded successfully.")
        print("Matrix shape:", self.tfidf_matrix.shape)
        print("Documents:", len(self.doc_ids))

    def fetch_raw_documents(self, doc_ids):
        if not doc_ids:
            return {}

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        placeholders = ",".join(["?"] * len(doc_ids))

        cursor.execute(f"""
        SELECT doc_id, raw_text
        FROM documents
        WHERE doc_id IN ({placeholders})
        """, doc_ids)

        rows = cursor.fetchall()
        conn.close()

        return {doc_id: raw_text for doc_id, raw_text in rows}

    def search(self, query: str, top_k: int = 10):
        processed_query = self.preprocessor.preprocess(query)

        if not processed_query.strip():
            return {
                "query": query,
                "processed_query": processed_query,
                "results": []
            }

        query_vector = self.vectorizer.transform([processed_query])

        scores = (self.tfidf_matrix @ query_vector.T).toarray().ravel()

        if np.max(scores) == 0:
            return {
                "query": query,
                "processed_query": processed_query,
                "results": []
            }

        top_k = min(top_k, len(scores))

        candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
        candidate_indices = candidate_indices[np.argsort(scores[candidate_indices])[::-1]]

        results_doc_ids = []
        results_scores = []

        for index in candidate_indices:
            score = float(scores[index])

            if score <= 0:
                continue

            doc_id = self.doc_ids[index]
            results_doc_ids.append(doc_id)
            results_scores.append(score)

        raw_documents = self.fetch_raw_documents(results_doc_ids)

        results = []

        for rank, (doc_id, score) in enumerate(zip(results_doc_ids, results_scores), start=1):
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "score": score,
                "raw_text": raw_documents.get(doc_id, "")
            })

        return {
            "query": query,
            "processed_query": processed_query,
            "results": results
        }