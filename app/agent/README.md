# Agentic RAG Step 2

Adds the generic Tool interface and AgentExecutor.

Pipeline:

Question -> Planner -> ExecutionPlan -> AgentExecutor -> Tools -> Evidence

The executor knows nothing about a particular book or question. It maps generic
evidence requirements such as `semantic`, `lexical`, `structural`, and `mixed`
to registered tools.

Current scope deliberately stops before real FAISS/BM25 integration.

Next:
Planner -> Executor -> Evidence Judge -> Replanner -> Retrieval/Reasoning
