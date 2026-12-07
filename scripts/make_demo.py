"""生成演示截图素材：跑一段「记忆保存→检索→人工介入」流程，渲染成终端风格 HTML。"""

import html
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from langgraph.types import Command
from agent.graph import build_graph
from agent.llm import LLM
from agent.memory import MemoryStore


def main() -> None:
    llm = LLM()
    store = MemoryStore(str(ROOT / "data" / "_demo.json"))
    store.memories = []
    store._save()
    app = build_graph(llm, store)

    lines = []

    def run(user_input, thread_id, resume=None):
        config = {"configurable": {"thread_id": thread_id}}
        lines.append(f"$ python main.py")
        lines.append(f"👤 你：{user_input}")
        if resume is None:
            r = app.invoke({"user_input": user_input}, config)
            snapshot = app.get_state(config)
            for task in snapshot.tasks or []:
                for it in getattr(task, "interrupts", []) or []:
                    p = it.value
                    lines.append(f"⏸️ 记忆冲突：新记忆「{p['memory']}」与「{p['conflict']}」冲突")
                    lines.append(f"   是否保存？(y/n) y")
                    r = app.invoke(Command(resume="y"), config)
        lines.append(f"🤖 {r['response'][:80]}…")
        if r.get("saved"):
            lines.append(f"💾 已保存 {len(r['saved'])} 条记忆")
        lines.append("")

    run("我住在北京，平时喜欢喝美式咖啡", "1")
    run("帮我推荐一款咖啡", "2")
    run("其实我搬到上海了", "3")

    shown = "\n".join(lines)
    esc = lambda s: html.escape(s)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#11111b;color:#cdd6f4;font-family:"Cascadia Code","Consolas","Courier New",monospace;font-size:13px;line-height:1.6;width:900px}}
.bar{{display:flex;align-items:center;gap:8px;background:#181825;padding:10px 14px;border-bottom:1px solid #313244}}
.dot{{width:12px;height:12px;border-radius:50%}}
.title{{margin-left:10px;color:#6c7086;font-size:12px}}
.term{{padding:16px 18px}}
pre{{white-space:pre-wrap;word-break:break-word;font-family:inherit}}
</style></head><body>
<div class="bar"><span class="dot" style="background:#f38ba8"></span><span class="dot" style="background:#fab387"></span><span class="dot" style="background:#a6e3a1"></span><span class="title">Memory Agent · 长期记忆 + 人工介入</span></div>
<div class="term"><pre>{esc(shown)}</pre></div>
</body></html>"""

    out_dir = ROOT / "assets"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "demo.html").write_text(html_doc, encoding="utf-8")
    print("已生成 assets/demo.html")


if __name__ == "__main__":
    main()
