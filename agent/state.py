"""图状态定义。"""

from typing import Dict, List, TypedDict


class State(TypedDict):
    user_input: str        # 用户输入
    memories: List[Dict]   # 检索到的长期记忆
    summary: str           # 短期记忆（对话摘要压缩）
    response: str          # 助手回复
    candidates: List[Dict] # 待保存的记忆候选 {content, conflicts}
    saved: List[str]       # 本轮已保存的记忆
