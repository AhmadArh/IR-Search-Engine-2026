
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from collections import Counter

import matplotlib.pyplot as plt


DB_PATH = Path("data/ir_project.db")

OUTPUT_DIR = Path("reports/dataset_statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_OUTPUT_PATH = OUTPUT_DIR / "dataset_statistics_summary.json"
TOP_TERMS_CSV_PATH = OUTPUT_DIR / "top_terms_processed_documents.csv"
TOP_TERMS_CHART_PATH = OUTPUT_DIR / "top_terms_processed_documents_chart.png"


TOP_N_TERMS = 30


def count_rows(cursor, table_name):
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    return cursor.fetchone()[0]


def safe_average(total, count):
    if count == 0:
        return 0.0

    return total / count


def compute_text_length_statistics(cursor, table_name, id_column, text_column):
    cursor.execute(f"SELECT {id_column}, {text_column} FROM {table_name}")

    count = 0
    total_tokens = 0
    min_tokens = None
    max_tokens = None
    min_id = None
    max_id = None

    for row_id, text in cursor:
        if text is None:
            tokens = []
        else:
            tokens = str(text).split()

        token_count = len(tokens)

        count += 1
        total_tokens += token_count

        if min_tokens is None or token_count < min_tokens:
            min_tokens = token_count
            min_id = row_id

        if max_tokens is None or token_count > max_tokens:
            max_tokens = token_count
            max_id = row_id

    return {
        "count": count,
        "average_tokens": safe_average(total_tokens, count),
        "min_tokens": min_tokens if min_tokens is not None else 0,
        "min_id": min_id,
        "max_tokens": max_tokens if max_tokens is not None else 0,
        "max_id": max_id
    }


def compute_processed_document_terms(cursor):
    cursor.execute("""
    SELECT processed_text
    FROM processed_documents
    """)

    term_counter = Counter()
    document_count = 0
    total_tokens = 0

    for (processed_text,) in cursor:
        if processed_text is None:
            tokens = []
        else:
            tokens = str(processed_text).split()

        document_count += 1
        total_tokens += len(tokens)
        term_counter.update(tokens)

    vocabulary_size = len(term_counter)
    top_terms = term_counter.most_common(TOP_N_TERMS)

    return {
        "document_count": document_count,
        "total_processed_tokens": total_tokens,
        "average_processed_tokens_per_document": safe_average(
            total_tokens,
            document_count
        ),
        "vocabulary_size": vocabulary_size,
        "top_terms": top_terms
    }


def compute_qrels_statistics(cursor):
    cursor.execute("""
    SELECT query_id, doc_id, relevance
    FROM qrels
    """)

    qrels_count = 0
    relevant_qrels_count = 0
    unique_query_ids = set()
    unique_doc_ids = set()
    relevance_counter = Counter()

    for query_id, doc_id, relevance in cursor:
        qrels_count += 1
        unique_query_ids.add(str(query_id))
        unique_doc_ids.add(str(doc_id))
        relevance_counter[int(relevance)] += 1

        if int(relevance) > 0:
            relevant_qrels_count += 1

    return {
        "qrels_count": qrels_count,
        "relevant_qrels_count": relevant_qrels_count,
        "unique_queries_in_qrels": len(unique_query_ids),
        "unique_documents_in_qrels": len(unique_doc_ids),
        "relevance_distribution": {
            str(key): value
            for key, value in sorted(relevance_counter.items())
        }
    }


def save_top_terms_csv(top_terms):
    with open(TOP_TERMS_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "term", "frequency"])

        for rank, (term, frequency) in enumerate(top_terms, start=1):
            writer.writerow([rank, term, frequency])


def save_top_terms_chart(top_terms):
    terms = [
        term
        for term, frequency in top_terms
    ]

    frequencies = [
        frequency
        for term, frequency in top_terms
    ]

    plt.figure(figsize=(14, 8))
    plt.barh(terms[::-1], frequencies[::-1])
    plt.xlabel("Frequency")
    plt.ylabel("Term")
    plt.title(f"Top {len(top_terms)} Terms in Processed Documents")
    plt.tight_layout()
    plt.savefig(TOP_TERMS_CHART_PATH, dpi=300)
    plt.close()


def main():
    print("Generating dataset statistics report...")

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    print("Counting rows...")

    documents_count = count_rows(cursor, "documents")
    queries_count = count_rows(cursor, "queries")
    qrels_count = count_rows(cursor, "qrels")
    processed_documents_count = count_rows(cursor, "processed_documents")
    processed_queries_count = count_rows(cursor, "processed_queries")

    print("Computing raw document length statistics...")
    raw_document_length_stats = compute_text_length_statistics(
        cursor=conn.cursor(),
        table_name="documents",
        id_column="doc_id",
        text_column="raw_text"
    )

    print("Computing raw query length statistics...")
    raw_query_length_stats = compute_text_length_statistics(
        cursor=conn.cursor(),
        table_name="queries",
        id_column="query_id",
        text_column="text"
    )

    print("Computing processed document length statistics...")
    processed_document_length_stats = compute_text_length_statistics(
        cursor=conn.cursor(),
        table_name="processed_documents",
        id_column="doc_id",
        text_column="processed_text"
    )

    print("Computing processed query length statistics...")
    processed_query_length_stats = compute_text_length_statistics(
        cursor=conn.cursor(),
        table_name="processed_queries",
        id_column="query_id",
        text_column="processed_text"
    )

    print("Computing qrels statistics...")
    qrels_statistics = compute_qrels_statistics(conn.cursor())

    print("Computing top terms and vocabulary size...")
    processed_terms_statistics = compute_processed_document_terms(conn.cursor())

    conn.close()

    save_top_terms_csv(processed_terms_statistics["top_terms"])
    save_top_terms_chart(processed_terms_statistics["top_terms"])

    summary = {
        "title": "Dataset Statistics Report",
        "dataset": {
            "name": "beir/quora/test",
            "documents_count": documents_count,
            "queries_count": queries_count,
            "qrels_count": qrels_count,
            "processed_documents_count": processed_documents_count,
            "processed_queries_count": processed_queries_count
        },
        "raw_document_length_statistics": raw_document_length_stats,
        "raw_query_length_statistics": raw_query_length_stats,
        "processed_document_length_statistics": processed_document_length_stats,
        "processed_query_length_statistics": processed_query_length_stats,
        "qrels_statistics": qrels_statistics,
        "processed_terms_statistics": {
            "total_processed_tokens": processed_terms_statistics["total_processed_tokens"],
            "average_processed_tokens_per_document": processed_terms_statistics[
                "average_processed_tokens_per_document"
            ],
            "vocabulary_size": processed_terms_statistics["vocabulary_size"],
            "top_terms_count": TOP_N_TERMS,
            "top_terms": [
                {
                    "rank": rank,
                    "term": term,
                    "frequency": frequency
                }
                for rank, (term, frequency) in enumerate(
                    processed_terms_statistics["top_terms"],
                    start=1
                )
            ]
        },
        "output_files": {
            "summary_json": str(SUMMARY_OUTPUT_PATH),
            "top_terms_csv": str(TOP_TERMS_CSV_PATH),
            "top_terms_chart": str(TOP_TERMS_CHART_PATH)
        },
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("\nDataset statistics report generated successfully.")

    print("\nSaved files:")
    print("-", SUMMARY_OUTPUT_PATH)
    print("-", TOP_TERMS_CSV_PATH)
    print("-", TOP_TERMS_CHART_PATH)

    print("\nMain counts:")
    print("Documents:", documents_count)
    print("Queries:", queries_count)
    print("Qrels:", qrels_count)
    print("Processed documents:", processed_documents_count)
    print("Processed queries:", processed_queries_count)

    print("\nVocabulary size:", processed_terms_statistics["vocabulary_size"])
    print("Average processed document tokens:",
          processed_terms_statistics["average_processed_tokens_per_document"])


if __name__ == "__main__":
    main()

