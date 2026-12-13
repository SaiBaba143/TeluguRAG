# Adapt these constructor arguments to your actual public interfaces.
def build_rag():
    from app.retrieval import Retriever
    from app.reranker import Reranker
    from app.llm import LLM
    from app.agent.planner import Planner
    from app.agent.query_aware_planner import QueryAwarePlanner
    from app.agent.query_understanding import QueryUnderstanding
    from app.agent.replanner import Replanner
    from app.agent.agentic_rag import AgenticRAG
    from app.agent.context_builder import ContextBuilder
    from app.agent.search_executor import SearchExecutor
    from app.agent.structural_retriever import StructuralRetriever
    from app.agent.multihop_executor import MultiHopExecutor

    retriever=Retriever()
    reranker=Reranker()
    llm=LLM()
    cb=ContextBuilder(retriever.chunks)
    sr=StructuralRetriever(retriever.chunks)
    executor=SearchExecutor(retriever,reranker,cb,sr)
    executor.multihop_executor=MultiHopExecutor(executor)
    qu=QueryUnderstanding(llm=llm)
    planner=QueryAwarePlanner(Planner())
    replanner=Replanner()
    return AgenticRAG(qu,planner,executor,llm,replanner,
                      evidence_judge=None,max_replans=1)
