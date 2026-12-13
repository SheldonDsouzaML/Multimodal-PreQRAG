from preqrag.classifier import QuestionClassifier


class IntentDetector:

    ROOT_CAUSE_KEYWORDS = [
        "why",
        "cause",
        "reason",
        "root cause",
        "problem"
    ]

    SUMMARY_KEYWORDS = [
        "summarize",
        "summary",
        "overview",
        "brief"
    ]

    COMPARISON_KEYWORDS = [
        "compare",
        "difference",
        "versus",
        "vs"
    ]

    @staticmethod
    def detect(query, classification=None):
        # Reuse the query planner's prediction instead of running classification twice.
        if classification is None:
            classification = QuestionClassifier.classify(query)
        if classification["is_multi_doc"]:
            # Check for comparison
            lower = query.lower()
            if any(k in lower for k in IntentDetector.COMPARISON_KEYWORDS):
                return "comparison"
            return "multi_document"

        query_lower = query.lower()
        for keyword in IntentDetector.ROOT_CAUSE_KEYWORDS:
            if keyword in query_lower:
                return "root_cause_analysis"

        for keyword in IntentDetector.SUMMARY_KEYWORDS:
            if keyword in query_lower:
                return "summarization"

        for keyword in IntentDetector.COMPARISON_KEYWORDS:
            if keyword in query_lower:
                return "comparison"

        return "single_document"

    @staticmethod
    def classify_question(query):
        return QuestionClassifier.classify(query)