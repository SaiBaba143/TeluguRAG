class AgenticRAG:
    """
    Cost-aware RAG orchestration.

    - Structural lookup: deterministic planner/retrieval/formatting; normally 0 LLM calls.
    - Simple semantic/entity QA: direct retrieval + one answer-generation call.
    - Multi-hop: existing planner + retrieval + one answer-generation call.
    - No automatic judge/replanner calls on every query. The answer prompt must
      abstain whenever the supplied evidence is insufficient.
    """

    def __init__(self, query_understanding, planner, executor, llm,
                 replanner=None, evidence_judge=None, max_replans=0):
        self.query_understanding = query_understanding
        self.planner = planner
        self.executor = executor
        self.llm = llm
        self.replanner = replanner
        self.evidence_judge = evidence_judge
        self.max_replans = 0  # Replanning is opt-in in a separate deliberate workflow.

    def ask(self, question):
        if not question or not str(question).strip():
            raise ValueError("question cannot be empty")
        question = str(question).strip()
        query = self.query_understanding.analyze(question)
        intent = query.get("intent", "semantic_qa")

        if intent == "structural_lookup":
            plan = self.planner.plan(question, query)
            execution = self.executor.execute_plan(plan)
            context = execution.get("context", [])
            answer = self._format_structural_lookup(query, context)
            if answer is None and context:
                answer = self.answer(question, self.format_context(context))
            if answer is None:
                answer = "సమాచారంలో సమాధానం లేదు"
            judgment = self._basic_judgment(context, "Structural metadata/evidence check.")
            return self._result(question, query, answer, plan, execution, judgment)

        if intent == "multi_hop":
            # Keep the planner for genuinely linked questions, but a malformed
            # planner response must not terminate the user's query.
            try:
                plan = self.planner.plan(question, query)
                execution = self.executor.execute_plan(plan)
                context = execution.get("context", [])
            except Exception as exc:
                plan = None
                fallback_task = {
                    "task_type": "semantic_search",
                    "query": question,
                    "top_k": 20,
                }
                fallback_result = self.executor.execute_task(
                    fallback_task, retrieval_top_k=12, rerank_top_k=6
                )
                context = fallback_result.get("results", fallback_result.get("expanded", [])) or []
                execution = {
                    "task_type": "multi_hop_fallback",
                    "tasks": [fallback_result],
                    "context": context,
                    "planner_error": str(exc),
                }
            if context:
                answer = self.answer(question, self.format_context(context[:12], max_chars=12000))
            else:
                answer = "సమాచారంలో సమాధానం లేదు"
            judgment = self._basic_judgment(context, "Multi-hop evidence retrieved; strict grounded synthesis used.")
            return self._result(question, query, answer, plan, execution, judgment)

        # Simple semantic/entity questions do not need an LLM planner, judge,
        # or replanner. SearchExecutor already performs retrieval/reranking/
        # context expansion for a semantic_search task.
        task = {
            "task_type": "semantic_search",
            "query": question,
            "top_k": 20,
        }
        task_result = self.executor.execute_task(
            task, retrieval_top_k=10, rerank_top_k=5
        )
        context = task_result.get("results", task_result.get("expanded", [])) or []
        execution = {
            "task_type": "direct_semantic",
            "tasks": [task_result],
            "context": context,
        }
        if context:
            answer = self.answer(question, self.format_context(context[:8], max_chars=8500))
        else:
            answer = "సమాచారంలో సమాధానం లేదు"
        judgment = self._basic_judgment(context, "Direct retrieval; no separate LLM evidence-judge call.")
        return self._result(question, query, answer, None, execution, judgment)

    @staticmethod
    def _basic_judgment(context, reason):
        return {
            "answerable": bool(context),
            "confidence": 0.5 if context else 0.0,
            "reason": reason if context else "No evidence was retrieved.",
        }

    @staticmethod
    def _result(question, query, answer, plan, execution, judgment):
        return {
            "question": question,
            "query": query,
            "answer": answer,
            "plan": plan,
            "execution": execution,
            "judgment": judgment,
            "attempts": [{
                "attempt": 0,
                "query": query,
                "plan": plan,
                "execution": execution,
                "judgment": judgment,
            }],
        }

    @staticmethod
    def _chunk_body(chunk):
        text = (chunk.get("text") or "").strip()
        if "\n\n" in text:
            return text.split("\n\n", 1)[1].strip()
        return text

    @classmethod
    def _format_structural_lookup(cls, query, context):
        if not isinstance(query, dict) or query.get("intent") != "structural_lookup":
            return None

        requested = {str(x).strip().lower() for x in (query.get("requested_fields") or ["shloka", "translation"])}
        chunks = [c for c in context if isinstance(c, dict)]
        relevant = []
        for c in chunks:
            if query.get("grantha") and c.get("grantha") != query["grantha"]:
                continue
            if str(c.get("chapter") or "") != str(query.get("chapter") or ""):
                continue
            requested_verse = str(query.get("verse") or "")
            actual_verse = str(c.get("verse") or "").split(".")[-1]
            if requested_verse and actual_verse != requested_verse:
                continue
            relevant.append(c)
        if not relevant:
            return None

        identities = {
            (c.get("grantha"), str(c.get("chapter") or ""), str(c.get("verse") or ""))
            for c in relevant if c.get("verse")
        }
        if query.get("verse") and len(identities) != 1:
            return None

        by_type = {}
        for c in relevant:
            by_type.setdefault(str(c.get("chunk_type", "")).lower(), c)

        parts = []
        first = relevant[0]
        heading = []
        if first.get("grantha"):
            heading.append(str(first["grantha"]))
        if first.get("chapter"):
            heading.append(f"అధ్యాయం {first['chapter']}")
        if first.get("verse"):
            heading.append(f"శ్లోకం {str(first['verse']).split('.')[-1]}")
        if heading:
            parts.append(" — ".join(heading))

        if "speaker" in requested:
            speakers = list(dict.fromkeys(
                str(c.get("speaker")).strip() for c in relevant if c.get("speaker")
            ))
            if not speakers:
                # Some ingestion formats put the speaker in the metadata header.
                import re
                for c in relevant:
                    m = re.search(r"(?:వక్త|speaker)\s*[:：]\s*([^\n|]+)", str(c.get("text", "")), re.I)
                    if m:
                        speakers.append(m.group(1).strip())
                speakers = list(dict.fromkeys(speakers))
            if not speakers:
                return None
            parts.extend(["వక్త:", ", ".join(speakers)])

        if "shloka" in requested:
            c = by_type.get("shloka")
            if not c:
                return None
            parts.extend(["మూల శ్లోకం:", cls._chunk_body(c)])
        if "translation" in requested:
            c = by_type.get("translation")
            if not c:
                return None
            parts.extend(["అనువాదం:", cls._chunk_body(c)])
        if "commentary" in requested:
            c = by_type.get("commentary")
            if not c:
                return None
            parts.extend(["భాష్యం:", cls._chunk_body(c)])
        return "\n\n".join(parts) if len(parts) > 1 else None

    def answer(self, question, context):
        prompt = f"""క్రింది retrieved evidence ను మాత్రమే ఆధారంగా తీసుకొని ప్రశ్నకు సమాధానం ఇవ్వండి.

కఠిన నియమాలు:
1. Retrieved context వెలుపలి జ్ఞానం ఉపయోగించవద్దు.
2. ప్రశ్నలోని ప్రతి భాగానికి ఆధారం ఉందో లేదో పరిశీలించండి.
3. అన్ని భాగాలకు ఆధారం లేకపోతే, ఆధారం ఉన్న భాగాన్ని మాత్రమే చెప్పి మిగతా భాగానికి "సమాచారంలో సమాధానం లేదు" అని స్పష్టంగా చెప్పండి.
4. ఆధారంలో లేని వ్యక్తులు, సంఘటనలు, కారణాలు, ఉద్దేశాలు లేదా క్రమాన్ని ఊహించవద్దు.
5. మూల శ్లోకం అడిగితే దాన్ని యథాతథంగా ఇవ్వండి.
6. సమాధానాన్ని సంక్షిప్తమైన సహజమైన తెలుగులో ఇవ్వండి.
7. ప్రశ్నకు సమాధానం retrieved evidence లో లేకపోతే ఖచ్చితంగా "సమాచారంలో సమాధానం లేదు" అని మాత్రమే చెప్పండి.

Retrieved evidence:
{context}

ప్రశ్న:
{question}

సమాధానం:
"""
        return self.llm.generate(prompt, temperature=0.1, max_tokens=700)

    @staticmethod
    def format_context(chunks, max_chars=10000):
        blocks = []
        for chunk in chunks:
            header = []
            for label, key in (
                ("గ్రంథం", "grantha"), ("అధ్యాయం", "chapter"),
                ("శ్లోకం", "verse"), ("రకం", "chunk_type"),
                ("వక్త", "speaker"),
            ):
                if chunk.get(key):
                    header.append(f"{label}: {chunk[key]}")
            blocks.append("\n".join(header) + "\n\n" + chunk.get("text", "").strip())
        rendered = "\n\n---\n\n".join(blocks)
        if len(rendered) > max_chars:
            rendered = rendered[:max_chars] + "\n[మిగిలిన context పరిమితి కారణంగా తొలగించబడింది]"
        return rendered
