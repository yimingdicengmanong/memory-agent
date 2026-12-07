"""评测脚本：记忆召回率 + 答案忠实度。

用法：python eval/evaluate.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.graph import build_graph
from agent.llm import LLM
from agent.memory import MemoryStore


def judge_faithfulness(llm: LLM, query: str, response: str, memory: str) -> bool:
    """LLM 评判：回答是否体现了给定记忆。"""
    system = "判断「回答」是否体现了「记忆」中的关键信息（如住在北京→回答提到北京）。只输出 yes 或 no。"
    user = f"记忆：{memory}\n问题：{query}\n回答：{response}"
    return llm.invoke(system, user).strip().lower().startswith("y")


def evaluate() -> None:
    llm = LLM()
    cases = json.loads(Path("eval/eval_set.json").read_text(encoding="utf-8"))

    recall_hits = 0
    faith_hits = 0
    print("=" * 56)
    print("评测集大小：", len(cases))
    print("=" * 56)

    for i, case in enumerate(cases, 1):
        store = MemoryStore("data/_eval_memory.json")
        store.memories = [{"id": "1", "content": case["memory"]}]
        store._save()

        app = build_graph(llm, store)
        config = {"configurable": {"thread_id": f"eval-{case['id']}"}}
        result = app.invoke({"user_input": case["query"]}, config)

        # 1. 记忆召回：检索节点是否返回了该记忆
        retrieved = [m["content"] for m in result.get("memories", [])]
        recall = any(case["memory"] in m or m in case["memory"] for m in retrieved)
        # 2. 忠实度：回答是否体现记忆
        faith = judge_faithfulness(llm, case["query"], result.get("response", ""), case["memory"])

        recall_hits += int(recall)
        faith_hits += int(faith)
        print(f"[{i}/{len(cases)}] 记忆={case['memory']} 召回={'✓' if recall else '✗'} 忠实={'✓' if faith else '✗'}")

    n = len(cases)
    print("=" * 56)
    print(f"记忆召回率: {recall_hits}/{n} = {recall_hits/n:.0%}")
    print(f"答案忠实度: {faith_hits}/{n} = {faith_hits/n:.0%}")
    print()
    print("说明：当前为 BM25 关键词检索基线。评测集包含「语义相关但字面不相关」")
    print("的查询（如『周末去处』→『住在北京』），BM25 无法语义召回；")
    print("生产环境应改用 Embedding 向量检索以提升召回率（见 docs/ARCHITECTURE.md）。")


if __name__ == "__main__":
    evaluate()
