# 🧠 Memory Agent（带长期记忆 + 评测 + 人工介入的个人助理）

![CI](https://github.com/yimingdicengmanong/memory-agent/actions/workflows/ci.yml/badge.svg)

基于 **LangGraph + 长期记忆 + 人工介入 + 评测** 的个人助理 Agent，对标大厂 JD 高频要求的
「Memory、Human-in-the-loop、Evaluation、Observability」四大能力。

## ✨ 特性

- **🧠 长期记忆**：跨会话记住用户的事实/偏好（住址、喜好、健康情况），BM25 检索，JSON 持久化
- **📝 短期记忆**：对话摘要压缩（超过 N 条自动压缩成要点，控制上下文长度）
- **⏸️ 人工介入（Human-in-the-loop）**：新记忆与旧记忆**语义冲突**时（如「住在北京」→「搬到上海」），
  用 LangGraph `interrupt()` 暂停，等你确认后再写入
- **📊 评测**：记忆召回率 + 答案忠实度（LLM 评判）
- **🔀 多模型路由**：DeepSeek / GPT-4o 任意 OpenAI 兼容模型，故障降级

## 🎬 演示

```
👤 你：我住在北京，平时喜欢喝美式咖啡
🤖 助手：北京的朋友你好呀～美式咖啡清爽提神…
💾 已保存 2 条记忆

👤 你：帮我推荐一款咖啡
🧠 检索到 1 条相关记忆
🤖 助手：你平时喜欢喝美式，推荐试试冷萃美式…（体现个性化记忆）

👤 你：其实我搬到上海了
⏸️ 检测到记忆冲突，需要你确认：
   新记忆：用户搬到上海
   与已有冲突：住在北京
   是否保存？(y/n)
```

![运行演示](assets/demo.png)

## 🏗️ 架构

```mermaid
flowchart LR
    S[用户输入] --> R[🧠 retrieve_memory<br/>检索长期记忆]
    R --> A[🤖 assistant<br/>生成回复]
    A --> E[📥 extract_candidates<br/>提取事实]
    E --> M[💾 save_memory<br/>保存记忆]
    M -->|语义冲突| H[⏸️ interrupt<br/>人工审批]
    H --> M
```

## 🚀 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入 DEEPSEEK_API_KEY

python main.py                 # 交互式对话
python main.py --reset         # 清空长期记忆
python eval/evaluate.py        # 跑评测
```

## 📁 目录结构

```
memory-agent/
├── main.py               # 交互入口（含摘要压缩 + 人工介入处理）
├── agent/
│   ├── state.py          # 图状态
│   ├── llm.py            # 多模型客户端
│   ├── memory.py         # 长期记忆（BM25 + JSON）
│   ├── nodes.py          # 节点（含 LLM 语义冲突检测 + interrupt）
│   └── graph.py          # LangGraph 图（checkpoint 短期记忆）
├── eval/
│   ├── eval_set.json     # 评测集
│   └── evaluate.py       # 记忆召回率 + 忠实度
└── docs/ARCHITECTURE.md
```

## 📄 License

[MIT](LICENSE)
