
from app.retrieval import Retriever
from app.reranker import Reranker
from app.llm import LLM

from app.agent.context_builder import ContextBuilder
from app.agent.agentic_rag import AgenticRAG
from app.agent.planner import Planner
from app.agent.replanner import Replanner
from app.agent.query_understanding import QueryUnderstanding
from app.agent.query_aware_planner import QueryAwarePlanner
from app.agent.structural_retriever import StructuralRetriever
from app.agent.search_executor import SearchExecutor
from app.agent.multihop_executor import MultiHopExecutor
from app.hierarchical_metadata import HierarchicalMetadataRouter


def build_rag():
    retriever = Retriever()
    reranker = Reranker()
    llm = LLM()

    query_understanding = QueryUnderstanding(llm=llm)
    planner = QueryAwarePlanner(Planner(llm=llm))
    replanner = Replanner(llm=llm)

    builder = ContextBuilder(retriever.chunks)
    metadata_router = HierarchicalMetadataRouter(
        "storage/hierarchical_metadata.json", retriever.embedding_model
    )
    structural_retriever = StructuralRetriever(retriever.chunks)
    executor = SearchExecutor(
        retriever, reranker, builder,
        structural_retriever=structural_retriever,
        metadata_router=metadata_router,
    )
    executor.multihop_executor = MultiHopExecutor(executor)

    return AgenticRAG(
        query_understanding=query_understanding,
        planner=planner,
        executor=executor,
        llm=llm,
        replanner=replanner,
        max_replans=1,
    )
