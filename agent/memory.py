"""长期记忆存储：BM25 关键词检索 + JSON 持久化。"""

import json
import math
from pathlib import Path
from typing import Dict, List

_STOP = {
    "的", "了", "是", "在", "和", "与", "或", "及", "有", "我", "你", "他", "她", "它",
    "这", "那", "个", "吗", "呢", "吧", "怎么", "什么", "为什么",
}


def _tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    for ch in "，。、；：？！,.;:!? \n\t()（）\"'":
        text = text.replace(ch, " ")
    toks: List[str] = []
    for part in text.split():
        part = part.strip()
        if not part:
            continue
        if len(part) <= 2:
            toks.append(part)
        else:
            toks.extend(part[i:i + 2] for i in range(len(part) - 1))
    return [t for t in toks if t not in _STOP]


class MemoryStore:
    """长期记忆：JSON 持久化 + BM25 检索。"""

    def __init__(self, path: str = "data/memory.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.memories: List[Dict] = self._load()

    def _load(self) -> List[Dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.path.write_text(
            json.dumps(self.memories, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def all(self) -> List[Dict]:
        return self.memories

    def add(self, content: str) -> str:
        mid = str(len(self.memories) + 1)
        self.memories.append({"id": mid, "content": content})
        self._save()
        return mid

    def update(self, mid: str, content: str) -> None:
        for m in self.memories:
            if m["id"] == mid:
                m["content"] = content
        self._save()

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """BM25 检索相关记忆。"""
        q = _tokenize(query)
        if not q or not self.memories:
            return []
        n = len(self.memories)
        docs = [_tokenize(m["content"]) for m in self.memories]
        df: Dict[str, int] = {}
        for toks in docs:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        avgdl = sum(len(t) for t in docs) / max(1, n)
        scored = []
        for i, toks in enumerate(docs):
            tf: Dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
                s += idf * tf[t] * 2.5 / (tf[t] + 1.5 * (0.25 + 0.75 * len(toks) / avgdl))
            if s > 0:
                scored.append((s, self.memories[i]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:top_k]]

    def find_similar(self, content: str, threshold: float = 0.3) -> List[Dict]:
        """查找与给定内容相似的记忆（用于冲突检测）。"""
        similar = []
        q = set(_tokenize(content))
        if not q:
            return similar
        for m in self.memories:
            toks = set(_tokenize(m["content"]))
            if not toks:
                continue
            overlap = len(q & toks) / max(1, len(q))
            if overlap >= threshold:
                similar.append(m)
        return similar
