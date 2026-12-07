"""各节点：检索记忆 / 生成回复 / 提取记忆候选 / 保存记忆（含人工介入）。"""

import json
from typing import Dict, List

from langgraph.types import interrupt

from .llm import LLM, parse_json
from .memory import MemoryStore
from .state import State


def make_retrieve_memory(store: MemoryStore):
    def retrieve_memory(state: State) -> Dict:
        memories = store.search(state["user_input"], top_k=3)
        if memories:
            print(f"🧠 检索到 {len(memories)} 条相关记忆")
        return {"memories": memories}

    return retrieve_memory


def make_assistant(llm: LLM):
    def assistant(state: State) -> Dict:
        ctx = []
        if state.get("summary"):
            ctx.append(f"[近期对话摘要]\n{state['summary']}")
        if state.get("memories"):
            ctx.append("[长期记忆]\n" + "\n".join(m["content"] for m in state["memories"]))
        system = (
            "你是贴心的个人助理。结合提供的长期记忆和对话摘要，个性化、自然地回复用户。"
            "如果长期记忆中有相关信息，自然地体现出来。中文回复。"
        )
        user = ("\n\n".join(ctx) + f"\n\n[用户]\n{state['user_input']}") if ctx else state["user_input"]
        response = llm.invoke(system, user)
        return {"response": response}

    return assistant


def make_extract_candidates(llm: LLM):
    def extract_candidates(state: State) -> Dict:
        system = (
            "从用户的输入中提取值得长期记住的「事实或偏好」（如：住址、喜好、职业、健康情况等）。"
            '只输出 JSON：{"facts": ["事实1", "事实2"]}，没有可提取的则输出空数组。'
        )
        obj = parse_json(llm.invoke(system, f"用户输入：{state['user_input']}\n助手回复：{state['response']}"))
        facts = obj.get("facts", [])
        return {"candidates": [{"content": f} for f in facts]}

    return extract_candidates


def make_save_memory(llm: LLM, store: MemoryStore):
    def _detect_conflicts(candidates: List[Dict], existing: List[Dict]) -> List[Dict]:
        """用 LLM 做语义冲突检测（如「住在北京」与「搬到上海」）。"""
        if not existing:
            return []
        system = (
            "判断每个「新事实」是否与「已有记忆」在语义上冲突（矛盾或需要更新，"
            '如"住在北京"与"搬到上海"冲突）。'
            '只输出 JSON：{"conflicts": [{"fact": "新事实", "memory": "冲突的已有记忆"}]}'
        )
        user = (
            "新事实：" + json.dumps([c["content"] for c in candidates], ensure_ascii=False) +
            "\n已有记忆：" + json.dumps([m["content"] for m in existing], ensure_ascii=False)
        )
        obj = parse_json(llm.invoke(system, user))
        return obj.get("conflicts", [])

    def save_memory(state: State) -> Dict:
        candidates = state.get("candidates", [])
        if not candidates:
            return {"saved": []}

        conflicts = _detect_conflicts(candidates, store.all())
        conflict_map = {c["fact"]: c for c in conflicts}

        saved = []
        for c in candidates:
            content = c["content"]
            if content in conflict_map:
                # 人工介入：冲突记忆需用户确认
                decision = interrupt({
                    "memory": content,
                    "conflict": conflict_map[content].get("memory", ""),
                })
                if decision == "y":
                    store.add(content)
                    saved.append(content)
            else:
                store.add(content)
                saved.append(content)
        if saved:
            print(f"💾 已保存 {len(saved)} 条记忆")
        return {"saved": saved}

    return save_memory
