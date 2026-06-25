
import math


class EvaluationService:
    @staticmethod
    def precision_at_k(ranked_doc_ids, relevant_docs, k=10):
        top_k_docs = ranked_doc_ids[:k]

        if k == 0:
            return 0.0

        hits = sum(1 for doc_id in top_k_docs if doc_id in relevant_docs)

        return hits / k

    @staticmethod
    def recall_at_k(ranked_doc_ids, relevant_docs, k=10):
        top_k_docs = ranked_doc_ids[:k]

        if not relevant_docs:
            return 0.0

        hits = sum(1 for doc_id in top_k_docs if doc_id in relevant_docs)

        return hits / len(relevant_docs)

    @staticmethod
    def f1_at_k(ranked_doc_ids, relevant_docs, k=10):
        precision = EvaluationService.precision_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        recall = EvaluationService.recall_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)

    @staticmethod
    def average_precision_at_k(ranked_doc_ids, relevant_docs, k=10):
        top_k_docs = ranked_doc_ids[:k]

        if not relevant_docs:
            return 0.0

        score = 0.0
        hits = 0

        for index, doc_id in enumerate(top_k_docs, start=1):
            if doc_id in relevant_docs:
                hits += 1
                score += hits / index

        denominator = min(len(relevant_docs), k)

        if denominator == 0:
            return 0.0

        return score / denominator

    @staticmethod
    def reciprocal_rank_at_k(ranked_doc_ids, relevant_docs, k=10):
        top_k_docs = ranked_doc_ids[:k]

        for index, doc_id in enumerate(top_k_docs, start=1):
            if doc_id in relevant_docs:
                return 1.0 / index

        return 0.0

    @staticmethod
    def dcg_at_k(ranked_doc_ids, relevance_scores, k=10):
        dcg = 0.0

        for index, doc_id in enumerate(ranked_doc_ids[:k], start=1):
            relevance = relevance_scores.get(doc_id, 0)

            if relevance > 0:
                dcg += (2 ** relevance - 1) / math.log2(index + 1)

        return dcg

    @staticmethod
    def ndcg_at_k(ranked_doc_ids, relevance_scores, k=10):
        dcg = EvaluationService.dcg_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevance_scores=relevance_scores,
            k=k
        )

        ideal_relevances = sorted(
            relevance_scores.values(),
            reverse=True
        )[:k]

        ideal_dcg = 0.0

        for index, relevance in enumerate(ideal_relevances, start=1):
            ideal_dcg += (2 ** relevance - 1) / math.log2(index + 1)

        if ideal_dcg == 0:
            return 0.0

        return dcg / ideal_dcg

    @staticmethod
    def evaluate_query(ranked_doc_ids, relevance_scores, k=10):
        relevant_docs = set(relevance_scores.keys())

        precision = EvaluationService.precision_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        recall = EvaluationService.recall_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        f1 = EvaluationService.f1_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        ap = EvaluationService.average_precision_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        mrr = EvaluationService.reciprocal_rank_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevant_docs=relevant_docs,
            k=k
        )

        ndcg = EvaluationService.ndcg_at_k(
            ranked_doc_ids=ranked_doc_ids,
            relevance_scores=relevance_scores,
            k=k
        )

        return {
            f"precision@{k}": precision,
            f"recall@{k}": recall,
            f"f1@{k}": f1,
            f"ap@{k}": ap,
            f"mrr@{k}": mrr,
            f"ndcg@{k}": ndcg
        }

