import json
import sqlite3
from pathlib import Path
from datetime import datetime


class RetrievalCacheService:
    def __init__(self, db_path: str = "data/ir_project.db"):
        """
        هذا الكلاس مسؤول عن تخزين وقراءة نتائج الاسترجاع المحسوبة مسبقًا.

        بدل أن نحسب TF-IDF و BM25 في كل Evaluation،
        نخزن ranked doc_ids في قاعدة البيانات ونقرأها لاحقًا بسرعة.
        """
        self.db_path = Path(db_path)
        self.create_table()

    def create_table(self):
        """
        إنشاء جدول retrieval_cache إذا لم يكن موجودًا.

        الجدول يخزن:
        - query_id
        - model_name مثل TF-IDF أو BM25
        - top_k مثل 100
        - parameters_key لتمييز إعدادات النموذج
        - ranked_doc_ids_json قائمة الوثائق المرتبة
        - scores_json درجات الوثائق، اختياري
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS retrieval_cache (
            query_id TEXT NOT NULL,
            model_name TEXT NOT NULL,
            top_k INTEGER NOT NULL,
            parameters_key TEXT NOT NULL,
            ranked_doc_ids_json TEXT NOT NULL,
            scores_json TEXT,
            created_at TEXT NOT NULL,
            PRIMARY KEY (
                query_id,
                model_name,
                top_k,
                parameters_key
            )
        )
        """)

        cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_retrieval_cache_query_model
        ON retrieval_cache (query_id, model_name)
        """)

        conn.commit()
        conn.close()

    def make_parameters_key(self, parameters: dict):
        """
        نحول parameters إلى JSON ثابت.

        السبب:
        نفس النموذج قد يعمل بإعدادات مختلفة.
        مثال:
        BM25 مع k1=1.5 و b=0.75
        يختلف عن BM25 مع k1=1.2 و b=0.5
        """
        return json.dumps(
            parameters,
            sort_keys=True,
            ensure_ascii=False
        )

    def get_cached_result(
        self,
        query_id: str,
        model_name: str,
        top_k: int,
        parameters: dict
    ):
        """
        قراءة نتيجة مخزنة مسبقًا من cache.

        إذا كانت النتيجة موجودة يرجع:
        {
            "ranked_doc_ids": [...],
            "scores": [...]
        }

        إذا غير موجودة يرجع None.
        """
        parameters_key = self.make_parameters_key(parameters)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
        SELECT ranked_doc_ids_json, scores_json
        FROM retrieval_cache
        WHERE query_id = ?
          AND model_name = ?
          AND top_k = ?
          AND parameters_key = ?
        """, (
            query_id,
            model_name,
            top_k,
            parameters_key
        ))

        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        ranked_doc_ids = json.loads(row[0])
        scores = json.loads(row[1]) if row[1] else []

        return {
            "ranked_doc_ids": ranked_doc_ids,
            "scores": scores
        }

    def save_result(
        self,
        query_id: str,
        model_name: str,
        top_k: int,
        parameters: dict,
        ranked_doc_ids,
        scores=None
    ):
        """
        حفظ نتيجة استرجاع داخل cache.

        نستخدم INSERT OR REPLACE:
        إذا كانت النتيجة موجودة سابقًا بنفس query/model/parameters
        يتم تحديثها.
        """
        parameters_key = self.make_parameters_key(parameters)

        ranked_doc_ids_json = json.dumps(
            ranked_doc_ids,
            ensure_ascii=False
        )

        scores_json = json.dumps(
            scores if scores is not None else [],
            ensure_ascii=False
        )

        created_at = datetime.now().isoformat(timespec="seconds")

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
        INSERT OR REPLACE INTO retrieval_cache (
            query_id,
            model_name,
            top_k,
            parameters_key,
            ranked_doc_ids_json,
            scores_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            query_id,
            model_name,
            top_k,
            parameters_key,
            ranked_doc_ids_json,
            scores_json,
            created_at
        ))

        conn.commit()
        conn.close()

    def count_cached_results(self):
        """
        يعرض عدد النتائج المخزنة لكل model.

        مثال بعد بناء cache:
        [
            ('TF-IDF', 10000),
            ('BM25', 10000)
        ]
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
        SELECT model_name, COUNT(*)
        FROM retrieval_cache
        GROUP BY model_name
        """)

        rows = cursor.fetchall()
        conn.close()

        return rows