"""命令行入口：带记忆的个人助理。

用法：
    python main.py            # 交互式对话
    python main.py --reset    # 清空长期记忆
"""

import sys

from langgraph.types import Command

from agent.graph import build_graph
from agent.llm import LLM
from agent.memory import MemoryStore

MAX_HISTORY = 6  # 短期记忆：超过该条数触发摘要压缩


def _reconfigure() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def summarize_history(llm: LLM, old_summary: str, history: list) -> str:
    """短期记忆：把历史对话压缩成摘要。"""
    text = "\n".join(f"用户：{h[0]}\n助手：{h[1]}" for h in history)
    system = "把下面的对话压缩成简洁的要点摘要（含用户提到的事实、偏好），用于后续对话上下文。"
    return llm.invoke(system, f"{'已有摘要：' + old_summary if old_summary else ''}\n\n{text}")


def main() -> None:
    _reconfigure()
    if "--reset" in sys.argv:
        store = MemoryStore()
        store.memories = []
        store._save()
        print("已清空长期记忆")
        return

    llm = LLM()
    store = MemoryStore()
    app = build_graph(llm, store)
    config = {"configurable": {"thread_id": "1"}}

    summary = ""
    history: list = []

    print("🧠 带长期记忆的个人助理（输入 exit 退出，/memory 查看记忆）")
    print("=" * 56)

    while True:
        try:
            user = input("\n👤 你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user:
            continue
        if user.lower() in ("exit", "quit", "退出"):
            break
        if user == "/memory":
            print("\n📚 长期记忆：")
            for m in store.all():
                print(f"  · {m['content']}")
            continue

        state = {"user_input": user, "summary": summary}
        result = app.invoke(state, config)

        # 检测人工介入：冲突记忆需用户确认
        snapshot = app.get_state(config)
        for task in snapshot.tasks or []:
            for it in getattr(task, "interrupts", []) or []:
                payload = it.value
                print(f"\n⏸️ 检测到记忆冲突，需要你确认：")
                print(f"   新记忆：{payload['memory']}")
                print(f"   与已有冲突：{payload['conflict']}")
                decision = input("   是否保存新记忆（保留旧的）？(y/n): ").strip().lower()
                result = app.invoke(Command(resume=decision), config)

        print(f"\n🤖 助手：\n{result['response']}")

        # 短期记忆：更新历史与摘要压缩
        history.append((user, result["response"]))
        if len(history) >= MAX_HISTORY:
            summary = summarize_history(llm, summary, history)
            history = []
            print("\n（📝 已对历史对话进行摘要压缩）")


if __name__ == "__main__":
    main()
