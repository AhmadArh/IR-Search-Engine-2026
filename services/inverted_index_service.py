import sqlite3
from pathlib import Path
from collections import Counter

import joblib

from services.preprocessing_service import PreprocessingService


class InvertedIndexService:
    def __init__(
        self,
        db_path: str = "data/ir_project.db",
        index_dir: str = "models/inverted_index"
    ):
        self.db_path = Path(db_path)
        self.index_dir = Path(index_dir)

        self.inverted_index_path = self.index_dir / "inverted_index.joblib"
        self.document_lengths_path = self.index_dir / "document_lengths.joblib"

        self.preprocessor = PreprocessingService(use_stemming=False)

        print("Loading inverted index...")
        self.inverted_index = joblib.load(self.inverted_index_path)

        print("Loading document lengths...")
        self.document_lengths = joblib.load(self.document_lengths_path)

        print("Inverted index loaded successfully.")
        print("Vocabulary size:", len(self.inverted_index))
        print("Documents:", len(self.document_lengths))

    def get_postings(self, term: str, limit: int = 20):
        """
        Fast term lookup.

        تأخذ كلمة واحدة وترجع أول documents تحتوي هذه الكلمة.
        """
        processed_terms = self.preprocessor.preprocess_tokens(term)

        if not processed_terms:
            return {
                "term": term,
                "processed_term": "",
                "document_frequency": 0,
                "postings": []
            }

        processed_term = processed_terms[0]

        postings = self.inverted_index.get(processed_term, [])

        return {
            "term": term,
            "processed_term": processed_term,
            "document_frequency": len(postings),
            "postings": postings[:limit]
        }

    def explain_query_terms(self, query: str, limit_per_term: int = 10):
        """
        Explainability.

        يوضح:
        - ما هي الكلمات الناتجة بعد preprocessing
        - كم document تحتوي كل كلمة
        - أمثلة عن postings
        """
        tokens = self.preprocessor.preprocess_tokens(query)

        explanations = []

        for token in tokens:
            postings = self.inverted_index.get(token, [])

            explanations.append({
                "term": token,
                "document_frequency": len(postings),
                "sample_postings": postings[:limit_per_term]
            })

        return {
            "query": query,
            "processed_tokens": tokens,
            "terms": explanations
        }

    def candidate_generation_or(self, query: str, top_k: int = 20):
        """
        Candidate Generation بطريقة OR.

        أي document يحتوي أي كلمة من كلمات query يصبح candidate.

        الترتيب هنا بسيط:
        - عدد matched terms
        - مجموع term frequencies
        """
        tokens = self.preprocessor.preprocess_tokens(query)

        candidate_scores = Counter()
        matched_terms_by_doc = {}

        for token in tokens:
            postings = self.inverted_index.get(token, [])

            for doc_id, frequency in postings:
                candidate_scores[doc_id] += frequency

                if doc_id not in matched_terms_by_doc:
                    matched_terms_by_doc[doc_id] = []

                matched_terms_by_doc[doc_id].append(token)

        ranked_doc_ids = [
            doc_id
            for doc_id, _ in candidate_scores.most_common(top_k)
        ]

        raw_documents = self.fetch_raw_documents(ranked_doc_ids)

        results = []

        for rank, doc_id in enumerate(ranked_doc_ids, start=1):
            matched_terms = matched_terms_by_doc.get(doc_id, [])

            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "score": candidate_scores[doc_id],
                "matched_terms": sorted(set(matched_terms)),
                "matched_terms_count": len(set(matched_terms)),
                "document_length": self.document_lengths.get(doc_id, 0),
                "raw_text": raw_documents.get(doc_id, "")
            })

        return {
            "query": query,
            "processed_tokens": tokens,
            "method": "Inverted Index OR Candidate Generation",
            "results": results
        }

    def boolean_and_search(self, query: str, top_k: int = 20):
        """
        Boolean AND Search.

        يرجع documents التي تحتوي كل كلمات query بعد preprocessing.
        """
        tokens = self.preprocessor.preprocess_tokens(query)

        if not tokens:
            return {
                "query": query,
                "processed_tokens": [],
                "method": "Boolean AND Search",
                "results": []
            }

        postings_sets = []

        for token in tokens:
            postings = self.inverted_index.get(token, [])
            doc_ids = {doc_id for doc_id, _ in postings}
            postings_sets.append(doc_ids)

        if not postings_sets:
            candidate_doc_ids = set()
        else:
            candidate_doc_ids = set.intersection(*postings_sets)

        candidate_scores = Counter()

        for token in tokens:
            postings = self.inverted_index.get(token, [])

            for doc_id, frequency in postings:
                if doc_id in candidate_doc_ids:
                    candidate_scores[doc_id] += frequency

        ranked_doc_ids = [
            doc_id
            for doc_id, _ in candidate_scores.most_common(top_k)
        ]

        raw_documents = self.fetch_raw_documents(ranked_doc_ids)

        results = []

        for rank, doc_id in enumerate(ranked_doc_ids, start=1):
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "score": candidate_scores[doc_id],
                "matched_terms": tokens,
                "document_length": self.document_lengths.get(doc_id, 0),
                "raw_text": raw_documents.get(doc_id, "")
            })

        return {
            "query": query,
            "processed_tokens": tokens,
            "method": "Boolean AND Search",
            "results": results
        }

    def fetch_raw_documents(self, doc_ids):
        """
        مهم جدًا:
        نقرأ النص الأصلي raw_text من database حسب doc_id.
        لا نعرض processed_text.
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