from app.retrieval import Retriever
from app.reranker import Reranker
from app.llm import LLM
from app.agent.executor import SearchExecutor
from app.agent.context_builder import ContextBuilder
from app.agent.agentic_rag import AgenticRAG
from app.agent.planner import Planner
from app.agent.replanner import Replanner

def build_rag():
    retriever = Retriever()
    reranker = Reranker()
    llm = LLM()
    builder = ContextBuilder(retriever.chunks)
    executor = SearchExecutor(retriever, reranker, builder)

    # Adjust only these constructors if your existing Planner/Replanner
    # use a different public constructor.
    planner = Planner(llm=llm)
    replanner = Replanner()

    return AgenticRAG(planner, executor, llm, replanner, max_replans=1)
