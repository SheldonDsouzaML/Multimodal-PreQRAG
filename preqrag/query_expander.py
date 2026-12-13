from preqrag.classifier import QuestionClassifier
from preqrag.rewriter import QuestionRewriter


class QueryExpander:

    @staticmethod
    def expand(query):
        classification = QuestionClassifier.classify(query)
        rewrite_result = QuestionRewriter.rewrite(
            query,
            is_multi_doc=classification["is_multi_doc"],
        )
        return rewrite_result.get("expanded_queries", [query])

    @staticmethod
    def rewrite(query, is_multi_doc=False):
        return QuestionRewriter.rewrite(query, is_multi_doc=is_multi_doc)