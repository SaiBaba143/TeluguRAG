class AgenticRAG:
    """Unified Query Understanding -> Planner -> Executor -> Judge -> LLM."""
    def __init__(self, query_understanding, planner, executor, llm,
                 replanner=None, evidence_judge=None, max_replans=1):
        self.query_understanding = query_understanding
        self.planner = planner
        self.executor = executor
        self.llm = llm
        self.replanner = replanner
        self.evidence_judge = evidence_judge
        self.max_replans = max(0, int(max_replans))

    def ask(self, question):
        if not question or not question.strip():
            raise ValueError("question cannot be empty")
        question = question.strip()
        query = self.query_understanding.analyze(question)
        plan = self.planner.plan(question, query)
        attempts = []

        for attempt in range(self.max_replans + 1):
            execution = self.executor.execute_plan(plan)
            context = execution.get("context", [])
            judgment = self._judge(question, context)
            attempts.append({"attempt": attempt, "query": query,
                             "plan": plan, "execution": execution,
                             "judgment": judgment})

            if judgment["answerable"]:
                return {
                    "question": question,
                    "query": query,
                    "answer": self.answer(question, self.format_context(context)),
                    "plan": plan,
                    "execution": execution,
                    "judgment": judgment,
                    "attempts": attempts,
                }

            if attempt >= self.max_replans or self.replanner is None:
                break
            plan = self._replan(question, query, plan, execution, judgment)

        return {
            "question": question,
            "query": query,
            "answer": "సమాచారంలో సమాధానం లేదు",
            "plan": plan,
            "execution": attempts[-1]["execution"],
            "judgment": attempts[-1]["judgment"],
            "attempts": attempts,
        }

    def _judge(self, question, context):
        if self.evidence_judge is None:
            return {"answerable": bool(context),
                    "confidence": 1.0 if context else 0.0,
                    "reason": "Evidence judge not configured."}
        return self.evidence_judge.judge(question, context)

    def _replan(self, question, query, plan, execution, judgment):
        method = self.replanner.replan
        try:
            return method(question, query, plan, execution, judgment)
        except TypeError:
            try:
                return method(question, plan, execution, judgment)
            except TypeError:
                return method(question, plan, execution)

    def answer(self, question, context):
        prompt = f"""క్రింది సమాచారాన్ని మాత్రమే ఉపయోగించి ప్రశ్నకు సమాధానం ఇవ్వండి.

నియమాలు:
1. మీ స్వంత జ్ఞానాన్ని ఉపయోగించవద్దు.
2. సమాచారంలో లేని విషయాలను ఊహించవద్దు.
3. సమాధానం సమాచారంలో లేకపోతే "సమాచారంలో సమాధానం లేదు" అని చెప్పండి.
4. స్పష్టమైన, సహజమైన తెలుగులో సమాధానం ఇవ్వండి.
5. బహుళ evidence pieces ఉంటే వాటిని కలిపి సమాధానం ఇవ్వండి.

సమాచారం:
{context}

ప్రశ్న:
{question}

సమాధానం:
"""
        return self.llm.generate(prompt)

    @staticmethod
    def format_context(chunks):
        blocks = []
        for c in chunks:
            header = []
            for label, key in (("గ్రంథం","grantha"),("అధ్యాయం","chapter"),
                               ("శ్లోకం","verse"),("రకం","chunk_type"),
                               ("వక్త","speaker")):
                if c.get(key):
                    header.append(f"{label}: {c[key]}")
            blocks.append("\n".join(header) + "\n\n" + c.get("text","").strip())
        return "\n\n---\n\n".join(blocks)
