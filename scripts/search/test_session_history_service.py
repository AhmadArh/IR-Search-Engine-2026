from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from services.session_history_service import SessionHistoryService


def print_result(title, result, history):
    print("=" * 80)
    print(title)
    print("Original:", result["original_query"])
    print("Decision:", result["decision"])
    print("Reason:", result["reason"])
    print("Similarity:", round(result["similarity_score"], 4))
    print("Overlap terms:", result["overlap_terms"])
    print("Generic follow-up:", result["is_generic_followup"])
    print("History terms added:", result["history_terms"])
    print("Contextual:", result["contextual_query"])
    print("Should reset history:", result["should_reset_history"])
    print("Current history:", history)


def main():
    service = SessionHistoryService()
    history = []

    q1 = "how to invest in stock market"
    result1 = service.build_contextual_query(q1, history, mode="hybrid")
    history = service.update_history(
        history,
        q1,
        reset_history=result1["should_reset_history"]
    )
    print_result("Query 1", result1, history)

    q2 = "best apps"
    result2 = service.build_contextual_query(q2, history, mode="hybrid")
    history = service.update_history(
        history,
        q2,
        reset_history=result2["should_reset_history"]
    )
    print_result("Query 2 - Generic follow-up should use history", result2, history)

    q3 = "symptoms of flu"
    result3 = service.build_contextual_query(q3, history, mode="hybrid")
    history = service.update_history(
        history,
        q3,
        reset_history=result3["should_reset_history"]
    )
    print_result("Query 3 - New topic should skip and reset history", result3, history)

    q4 = "best treatment"
    result4 = service.build_contextual_query(q4, history, mode="hybrid")
    history = service.update_history(
        history,
        q4,
        reset_history=result4["should_reset_history"]
    )
    print_result("Query 4 - Generic follow-up should now use flu context", result4, history)

    print("=" * 80)
    print("Final history:")
    for item in history:
        print("-", item)


if __name__ == "__main__":
    main()