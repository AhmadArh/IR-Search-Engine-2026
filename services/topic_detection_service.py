from collections import Counter, defaultdict
from pathlib import Path
import re

import matplotlib.pyplot as plt
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


class TopicDetectionService:
    """
    Analysis-only Topic Detection on retrieved search results.

    Important:
    - This service runs AFTER retrieval.
    - It does NOT change ranking.
    - It does NOT change scores.
    - It does NOT filter, add, or remove retrieved documents.
    - It only analyzes the raw_text of the already retrieved results and explains their main topics.
    """

    def __init__(
        self,
        output_dir="reports/topic_detection",
        max_documents=50,
        max_features=3000,
        random_state=42
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.max_documents = int(max_documents)
        self.max_features = int(max_features)
        self.random_state = int(random_state)

    def _clean_text(self, text):
        text = str(text or "").lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"[^a-z0-9\s\-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _normalize_label_part(self, term):
        term = str(term or "").strip()
        term = re.sub(r"\s+", " ", term)

        # Keep label short and readable.
        words = term.split()
        if len(words) > 3:
            term = " ".join(words[:3])

        return term.title()

    def _build_topic_label(self, top_terms, max_parts=3):
        """
        Build a readable suggested label from the strongest topic terms.

        This is NOT supervised classification.
        It is only an interpretation of the unsupervised top terms.
        """
        selected_terms = []

        for term in top_terms or []:
            clean_term = str(term or "").strip().lower()
            if not clean_term:
                continue

            # Avoid near-duplicates such as:
            # "kohinoor diamond" and "kohinoor"
            duplicate = False
            for existing in selected_terms:
                if clean_term in existing or existing in clean_term:
                    duplicate = True
                    break

            if not duplicate:
                selected_terms.append(clean_term)

            if len(selected_terms) >= int(max_parts):
                break

        if not selected_terms:
            return "Unclear Topic"

        return " / ".join(
            self._normalize_label_part(term)
            for term in selected_terms
        )

    def _format_feature_context(self, feature_context):
        """
        Explain how this feature is connected with other extra features.

        Topic Detection is the final analysis layer:
        Query Refinement / Session History -> Retrieval / Hybrid / Vector Store -> Topic Detection.
        """
        feature_context = feature_context or {}

        selected_model = feature_context.get("selected_model", "Unknown")
        query_refinement_active = feature_context.get("query_refinement_active", False)
        session_history_active = feature_context.get("session_history_active", False)
        vector_or_hybrid_note = feature_context.get(
            "vector_or_hybrid_note",
            "Selected retrieval model produced the ranked results before topic analysis."
        )
        final_query = feature_context.get("final_query", "")

        return [
            "#### Connected extra-features pipeline",
            f"- Query Refinement active: `{query_refinement_active}`",
            f"- Session History Personalization active: `{session_history_active}`",
            f"- Retrieval / Vector / Hybrid model: `{selected_model}`",
            f"- Retrieval note: `{vector_or_hybrid_note}`",
            f"- Final query analyzed: `{final_query}`",
            "- Pipeline: `Query Processing → Retrieval / Hybrid Search → Topic Detection analysis`",
            "- Important: `Topic Detection is the last step and does not modify ranking, scores, or retrieved documents.`",
            "",
        ]

    def _extract_documents(self, results):
        documents = []

        # Some search services return a list directly.
        # TF-IDF/BM25 may return a dictionary like:
        # {"query": ..., "processed_query": ..., "results": [...]}
        # Topic Detection supports both formats without changing the search output.
        if isinstance(results, dict):
            results = results.get("results", [])

        for item in results or []:
            if not isinstance(item, dict):
                continue

            doc_id = str(
                item.get("doc_id")
                or item.get("document_id")
                or item.get("id")
                or ""
            ).strip()

            raw_text = str(
                item.get("raw_text")
                or item.get("text")
                or item.get("content")
                or ""
            ).strip()

            clean_text = self._clean_text(raw_text)

            # Keep only documents with enough text for topic modeling.
            if doc_id and len(clean_text.split()) >= 5:
                documents.append({
                    "doc_id": doc_id,
                    "text": clean_text,
                    "raw_text": raw_text,
                })

            if len(documents) >= self.max_documents:
                break

        return documents

    def detect_topics(
        self,
        results,
        n_topics=3,
        top_words=8,
        chart_filename="topic_distribution_latest.png",
        feature_context=None
    ):
        """
        Analyze already retrieved results and return:
        - Markdown description of detected topics.
        - Path to a chart image.

        The input results are not modified.
        """

        documents = self._extract_documents(results)

        if len(documents) < 3:
            lines = [
                "### Topic Detection on Retrieved Results",
                "",
                "- Status: `ON`",
                "- Role: `Analysis only; ranking and scores were not changed.`",
                "",
            ]
            lines.extend(self._format_feature_context(feature_context))
            lines.append(
                "There are not enough retrieved documents with usable raw text for topic detection. "
                "Increase Top K or use a query that returns richer results."
            )
            return "\n".join(lines), None

        n_topics = max(2, int(n_topics))
        top_words = max(3, int(top_words))
        n_topics = min(n_topics, len(documents))

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=self.max_features,
            min_df=1,
            max_df=0.95,
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform([doc["text"] for doc in documents])

        if matrix.shape[1] < n_topics:
            lines = [
                "### Topic Detection on Retrieved Results",
                "",
                "- Status: `ON`",
                "- Role: `Analysis only; ranking and scores were not changed.`",
                "",
            ]
            lines.extend(self._format_feature_context(feature_context))
            lines.append(
                "Topic Detection could not build enough useful terms from the retrieved results. "
                "Try another query or increase Top K."
            )
            return "\n".join(lines), None

        nmf_model = NMF(
            n_components=n_topics,
            init="nndsvda",
            random_state=self.random_state,
            max_iter=300
        )

        document_topic_matrix = nmf_model.fit_transform(matrix)
        topic_assignments = document_topic_matrix.argmax(axis=1)

        feature_names = vectorizer.get_feature_names_out()
        topic_counts = Counter(topic_assignments)

        topic_top_terms = {}
        topic_labels_readable = {}
        representative_docs = defaultdict(list)

        for topic_index, component in enumerate(nmf_model.components_):
            top_indices = component.argsort()[::-1][:top_words]
            topic_top_terms[topic_index] = [
                feature_names[index]
                for index in top_indices
            ]
            topic_labels_readable[topic_index] = self._build_topic_label(
                topic_top_terms[topic_index],
                max_parts=3
            )

        for doc, topic_index in zip(documents, topic_assignments):
            if len(representative_docs[int(topic_index)]) < 3:
                representative_docs[int(topic_index)].append(doc["doc_id"])

        chart_path = self.output_dir / chart_filename

        topic_labels = [
            f"Topic {index + 1}: {topic_labels_readable.get(index, '')[:40]}"
            for index in range(n_topics)
        ]
        topic_values = [topic_counts.get(index, 0) for index in range(n_topics)]

        # Compact horizontal bar chart:
        # Long suggested labels are easier to read on the y-axis.
        figure_height = max(2.8, 0.65 * n_topics + 1.6)
        plt.figure(figsize=(7.2, figure_height))
        bars = plt.barh(topic_labels, topic_values)
        plt.title("Topic distribution among retrieved results", fontsize=11)
        plt.xlabel("Number of retrieved documents", fontsize=10)
        plt.ylabel("Detected topic", fontsize=10)
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)

        max_value = max(topic_values) if topic_values else 1
        plt.xlim(0, max_value + 1)

        for bar, value in zip(bars, topic_values):
            plt.text(
                bar.get_width() + 0.05,
                bar.get_y() + bar.get_height() / 2,
                str(value),
                va="center",
                fontsize=9
            )

        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(chart_path, dpi=120, bbox_inches="tight")
        plt.close()

        lines = [
            "### Topic Detection on Retrieved Results",
            "",
            "- Status: `ON`",
            "- Role: `Analysis only after retrieval`",
            "- Ranking changed: `No`",
            "- Scores changed: `No`",
            "- Retrieved documents changed: `No`",
            "",
        ]

        lines.extend(self._format_feature_context(feature_context))

        lines.extend([
            f"- Method: `TF-IDF + NMF topic modeling`",
            f"- Documents analyzed: `{len(documents)}`",
            f"- Number of topics: `{n_topics}`",
            f"- Top words per topic: `{top_words}`",
            "",
            "The selected retrieval model produced the results first. "
            "Topic Detection then analyzed the raw text of those already retrieved results to explain their main themes.",
            "",
        ])

        for topic_index in range(n_topics):
            words = ", ".join(topic_top_terms.get(topic_index, []))
            docs = ", ".join(representative_docs.get(topic_index, [])) or "None"
            suggested_label = topic_labels_readable.get(topic_index, "Unclear Topic")
            topic_doc_count = topic_counts.get(topic_index, 0)
            topic_share = (topic_doc_count / len(documents)) * 100 if documents else 0.0

            lines.extend([
                f"#### Topic {topic_index + 1}: {suggested_label}",
                f"- Suggested topic label: `{suggested_label}`",
                f"- Label type: `Suggested from top terms, not supervised classification`",
                f"- Retrieved documents in this topic: `{topic_doc_count}`",
                f"- Topic share among analyzed results: `{topic_share:.1f}%`",
                f"- Top terms: `{words}`",
                f"- Example doc IDs: `{docs}`",
                "",
            ])

        lines.extend([
            "#### Evaluation note",
            "This feature is not a ranking improvement method. "
            "The official retrieval evaluation remains MAP@10, nDCG@10, Precision@10, and Recall@10 using qrels. "
            "Topic Detection is evaluated as an interpretability and analysis feature through topic labels, topic terms, and the distribution chart.",
        ])

        return "\n".join(lines), str(chart_path)
