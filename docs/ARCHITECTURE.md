# 架构详解

## 1. 为什么做这个项目

对标 2026 大厂 Agent 岗位 JD 的高频要求，本项目重点补足四个「工程化」能力：

| 能力 | JD 要求 | 本项目实现 |
|------|---------|-----------|
| Memory | 短期/长期记忆、上下文压缩 | 长期记忆 BM25 检索 + 短期摘要压缩 |
| Human-in-the-loop | 人工介入 | LangGraph `interrupt()` 语义冲突审批 |
| Evaluation | 评测与可观测性 | 记忆召回率 + 答案忠实度（LLM 评判） |
| Observability | 调用追踪 | 每个节点打印执行日志 |

## 2. 记忆设计

### 长期记忆（`agent/memory.py`）

- 存储：`data/memory.json`（结构化 JSON）
- 检索：BM25 关键词检索（语义冲突检测交给 LLM）
- 特点：跨会话持久化，可增删查

### 短期记忆（`agent/graph.py` + `main.py`）

- LangGraph `MemorySaver` checkpoint：同一 `thread_id` 跨轮保持状态
- 摘要压缩：历史对话超过 6 条，用 LLM 压缩成要点，控制上下文长度

## 3. 人工介入（核心）

```mermaid
flowchart LR
    E[extract_candidates] --> D{LLM 检测语义冲突}
    D -->|无冲突| S[自动保存]
    D -->|有冲突| I[interrupt 暂停]
    I -->|用户确认| S
```

关键点：**冲突检测用 LLM 而非关键词**——「住在北京」和「搬到上海」在字符上不相似，
但语义上矛盾，只有 LLM 能识别。

LangGraph 流程：
1. `app.invoke(state, config)` → 在 interrupt 处暂停
2. `app.get_state(config).tasks[].interrupts[]` → 取出待审批内容
3. `app.invoke(Command(resume="y"), config)` → 恢复执行

## 4. 评测（`eval/evaluate.py`）

| 指标 | 含义 |
|------|------|
| 记忆召回率 | 检索节点是否召回正确记忆 |
| 答案忠实度 | 回答是否体现记忆（LLM 评判） |

评测集 `eval/eval_set.json` 每项含 `memory / query / expect`。

## 5. 扩展点

- **向量记忆**：BM25 换成 Embedding + 余弦相似度（`OPENAI_API_KEY` 即可启用）
- **记忆淘汰**：按时间/重要性淘汰过期记忆
- **持久化检查点**：MemorySaver 换成 SQLite/Postgres
- **评测框架**：接入 Ragas 做更全面的指标
