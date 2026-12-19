"""Build the Agentic RAG pipeline with one shared Groq LLM client."""


def build_rag():
    from app.retrieval import Retriever
    from app.reranker import Reranker
    from app.llm import LLM
    from app.agent.planner import Planner
    from app.agent.query_aware_planner import QueryAwarePlanner
    from app.agent.query_understanding import QueryUnderstanding
    from app.agent.replanner import Replanner
    from app.agent.evidence_judge import EvidenceJudge
    from app.agent.agentic_rag import AgenticRAG
    from app.agent.context_builder import ContextBuilder
    from app.agent.search_executor import SearchExecutor
    from app.agent.structural_retriever import StructuralRetriever
    from app.agent.multihop_executor import MultiHopExecutor
    from app.hierarchical_metadata import HierarchicalMetadataRouter

    retriever = Retriever()
    reranker = Reranker()
    llm = LLM()

    context_builder = ContextBuilder(retriever.chunks)
    structural_retriever = StructuralRetriever(retriever.chunks)
    metadata_router = HierarchicalMetadataRouter(
        "storage/hierarchical_metadata.json",
        embedding_model=retriever.embedding_model,
    )

    executor = SearchExecutor(
        retriever=retriever,
        reranker=reranker,
        context_builder=context_builder,
        structural_retriever=structural_retriever,
        metadata_router=metadata_router,
    )
    executor.multihop_executor = MultiHopExecutor(executor)

    query_understanding = QueryUnderstanding(llm=llm)
    planner = QueryAwarePlanner(Planner(llm=llm))
    replanner = Replanner(llm=llm)
    evidence_judge = EvidenceJudge(llm=llm)

    return AgenticRAG(
        query_understanding=query_understanding,
        planner=planner,
        executor=executor,
        llm=llm,
        replanner=replanner,
        evidence_judge=evidence_judge,
        max_replans=1,
    )
