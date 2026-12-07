"""长期记忆存储：向量检索（Embedding）+ BM25 关键词检索，JSON 持久化。

检索策略：
- 配置了 OPENAI_API_KEY → 向量语义检索（优先，语义召回更强）
- 否则 → BM25 关键词检索（兜底，无需额外 Key）
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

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


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb + 1e-9)


class MemoryStore:
    """长期记忆：JSON 持久化 + 向量/BM25 混合检索。"""

    def __init__(self, path: str = "data/memory.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.memories: List[Dict] = self._load()
        # 有 OpenAI Key 则启用向量检索
        self.use_vector = bool(os.getenv("OPENAI_API_KEY"))
        self.vectors: Optional[List[List[float]]] = None
        if self.use_vector:
            self._build_vectors()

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
        self._build_vectors()
        return mid

    def update(self, mid: str, content: str) -> None:
        for m in self.memories:
            if m["id"] == mid:
                m["content"] = content
        self._save()
        self._build_vectors()

    # ---------------- 向量检索 ----------------
    def _embed(self, texts: List[str]) -> List[List[float]]:
        from openai import OpenAI

        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [r.embedding for r in resp.data]

    def _build_vectors(self) -> None:
        if not self.use_vector or not self.memories:
            self.vectors = None
            return
        try:
            self.vectors = self._embed([m["content"] for m in self.memories])
        except Exception as e:
            print(f"[warn] 向量索引构建失败，回退 BM25：{e}")
            self.vectors = None

    def _vector_search(self, query: str, top_k: int) -> List[Dict]:
        if self.vectors is None:
            return []
        qv = self._embed([query])[0]
        sims = [_cosine(qv, v) for v in self.vectors]
        order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
        return [self.memories[i] for i in order if sims[i] > 0]

    # ---------------- BM25 检索 ----------------
    def _bm25_search(self, query: str, top_k: int) -> List[Dict]:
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

    # ---------------- 对外检索 ----------------
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """向量检索优先，回退 BM25。"""
        if self.use_vector and self.vectors is not None:
            result = self._vector_search(query, top_k)
            if result:
                return result
        return self._bm25_search(query, top_k)

    def find_similar(self, content: str, threshold: float = 0.3) -> List[Dict]:
        """基于 BM25 词重叠查找相似记忆（用于粗筛，语义冲突检测由 LLM 负责）。"""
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
