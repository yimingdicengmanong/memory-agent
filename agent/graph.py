"""构建 LangGraph 图：检索记忆 → 生成回复 → 提取候选 → 保存（含人工介入）。"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .llm import LLM
from .memory import MemoryStore
from .nodes import (
    make_assistant,
    make_extract_candidates,
    make_retrieve_memory,
    make_save_memory,
)
from .state import State


def build_graph(llm: LLM, store: MemoryStore):
    graph = StateGraph(State)

    graph.add_node("retrieve_memory", make_retrieve_memory(store))
    graph.add_node("assistant", make_assistant(llm))
    graph.add_node("extract_candidates", make_extract_candidates(llm))
    graph.add_node("save_memory", make_save_memory(llm, store))

    graph.add_edge(START, "retrieve_memory")
    graph.add_edge("retrieve_memory", "assistant")
    graph.add_edge("assistant", "extract_candidates")
    graph.add_edge("extract_candidates", "save_memory")
    graph.add_edge("save_memory", END)

    # checkpointer 提供短期记忆：同一 thread_id 跨轮保持状态
    return graph.compile(checkpointer=MemorySaver())
