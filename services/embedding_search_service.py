import json
import sqlite3
from pathlib import Path

import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingSearchService:
    def __init__(
        self,
        db_path: str = "data/ir_project.db",
        embedding_dir: str = "models/embeddings"
    ):
        self.db_path = Path(db_path)
        self.embedding_dir = Path(embedding_dir)

        self.faiss_index_path = self.embedding_dir / "faiss.index"
        self.doc_ids_path = self.embedding_dir / "embedding_doc_ids.joblib"
        self.metadata_path = self.embedding_dir / "metadata.json"

        print("Loading embedding metadata...")
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.model_name = self.metadata["embedding_model"]

        local_model_path = Path("models/minilm_model")

        if local_model_path.exists():
            print("Trying to load MiniLM model from local cache...")
            self.model = SentenceTransformer(str(local_model_path))
            print("MiniLM model loaded from local cache.")
        else:
            print("Local MiniLM model not found.")
            print("Loading MiniLM model from HuggingFace...")
            self.model = SentenceTransformer(self.model_name)
            print("MiniLM model loaded from HuggingFace.")

        print("Loading FAISS index...")
        self.index = faiss.read_index(str(self.faiss_index_path))

        print("Loading embedding doc_ids...")
        self.doc_ids = joblib.load(self.doc_ids_path)


    def search(self, query: str, top_k: int = 10):
        """
        يحول query إلى embedding ثم يبحث في FAISS.

        ملاحظة:
        لأننا استخدمنا normalize_embeddings=True أثناء بناء الوثائق،
        نستخدم normalize_embeddings=True أيضًا للاستعلام.
        """

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k)

        scores = scores[0]
        indices = indices[0]

        ranked_doc_ids = []
        ranked_scores = []

        for score, index_position in zip(scores, indices):
            if index_position == -1:
                continue

            doc_id = self.doc_ids[index_position]

            ranked_doc_ids.append(doc_id)
            ranked_scores.append(float(score))

        raw_documents = self.fetch_raw_documents(ranked_doc_ids)

        results = []

        for rank, (doc_id, score) in enumerate(
            zip(ranked_doc_ids, ranked_scores),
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
            "method": "Embedding Search using FAISS",
            "embedding_model": self.model_name,
            "indexed_documents_count": self.index.ntotal,
            "top_k": top_k,
            "results": results
        }

    def fetch_raw_documents(self, doc_ids):
        """
        مهم جدًا:
        نعرض raw_text الأصلي من database حسب doc_id.
        لا نعرض النص المنظف.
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

        return {
            doc_id: raw_text
            for doc_id, raw_text in rows
        }