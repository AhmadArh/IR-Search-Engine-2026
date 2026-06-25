import sqlite3
from pathlib import Path

import joblib
import numpy as np

from services.preprocessing_service import PreprocessingService


class BM25SearchService:
    def __init__(
        self,
        db_path: str = "data/ir_project.db",
        bm25_dir: str = "models/bm25"
    ):
        self.db_path = Path(db_path)
        self.bm25_dir = Path(bm25_dir)

        self.index_path = self.bm25_dir / "index.joblib"
        self.doc_ids_path = self.bm25_dir / "doc_ids.joblib"

        self.preprocessor = PreprocessingService(use_stemming=False)

        self.bm25 = None
        self.doc_ids = None

        self.load_model()

    def load_model(self):
        print("Loading BM25 model files...")

        self.bm25 = joblib.load(self.index_path)
        self.doc_ids = joblib.load(self.doc_ids_path)

        print("BM25 model loaded successfully.")
        print("Documents:", len(self.doc_ids))

    def fetch_raw_documents(self, doc_ids):
        """
        قراءة raw_text من قاعدة البيانات حسب doc_id.
        هذا يحقق شرط المشروع: raw text يجب أن يُقرأ من DB وقت عرض النتائج.
        """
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
        query_tokens = self.preprocessor.preprocess_tokens(query)
        processed_query = " ".join(query_tokens)

        if not query_tokens:
            return {
                "query": query,
                "processed_query": processed_query,
                "results": []
            }

        scores = self.bm25.get_scores(query_tokens)

        if np.max(scores) <= 0:
            return {
                "query": query,
                "processed_query": processed_query,
                "results": []
            }

        top_k = min(top_k, len(scores))

        candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
        candidate_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ]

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

        for rank, (doc_id, score) in enumerate(
            zip(results_doc_ids, results_scores),
            start=1
        ):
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