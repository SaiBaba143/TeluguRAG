import inspect


class QueryAwarePlanner:
    """
    Adapter between QueryUnderstanding and an existing Planner.

    Preferred public interface:
        planner.plan(question, query)

    Backward-compatible interface:
        planner.plan(question)

    When the old one-argument Planner is used, the structured query is
    appended as explicit planning metadata. This avoids modifying the
    Retriever and keeps the adapter generic.
    """

    def __init__(self, planner):
        self.planner = planner

    def plan(self, question, query):
        method = self.planner.plan

        try:
            signature = inspect.signature(method)
            params = list(signature.parameters.values())
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in params
            )
            accepts_two = len(params) >= 2 or accepts_kwargs

            if accepts_two:
                return method(question, query)

        except (TypeError, ValueError):
            # Some callable implementations do not expose a signature.
            pass

        augmented_question = self._augment_question(question, query)
        return method(augmented_question)

    @staticmethod
    def _augment_question(question, query):
        return f"""USER QUESTION:
{question}

STRUCTURED QUERY UNDERSTANDING:
{query}

PLANNING INSTRUCTION:
Use the structured query as planning metadata. Generate search tasks
that retrieve the evidence required by the user's original question.
Do not answer the question here.
"""
