import json
import sqlite3
from pathlib import Path
from collections import defaultdict, Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = PROJECT_ROOT / "data" / "ir_project.db"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "models"
    / "search_suggestions"
    / "suggestions.json"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


MIN_PREFIX_LENGTH = 2
MAX_PHRASE_WORDS = 4
TOP_SUGGESTIONS_PER_PREFIX = 20


def normalize(text):
    return text.lower().strip()


def generate_phrases(text):
    words = normalize(text).split()

    phrases = []

    for n in range(1, min(MAX_PHRASE_WORDS, len(words)) + 1):
        phrase = " ".join(words[:n])

        if len(phrase) >= 3:
            phrases.append(phrase)

    return phrases


def main():
    print("Loading questions from database...")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT raw_text
        FROM documents
    """)

    rows = cursor.fetchall()

    conn.close()

    prefix_map = defaultdict(Counter)

    total = len(rows)

    for i, (question,) in enumerate(rows, start=1):

        if i % 50000 == 0:
            print(f"Processed {i:,}/{total:,}")

        phrases = generate_phrases(question)

        for phrase in phrases:

            for length in range(
                MIN_PREFIX_LENGTH,
                len(phrase) + 1
            ):
                prefix = phrase[:length]

                prefix_map[prefix][phrase] += 1

    print("Building final dictionary...")

    final_dict = {}

    for prefix, counter in prefix_map.items():

        suggestions = [
            phrase
            for phrase, _
            in counter.most_common(
                TOP_SUGGESTIONS_PER_PREFIX
            )
        ]

        final_dict[prefix] = suggestions

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            final_dict,
            f,
            ensure_ascii=False
        )

    print("Saved:")
    print(OUTPUT_PATH)

    print("Prefixes:", len(final_dict))


if __name__ == "__main__":
    main()