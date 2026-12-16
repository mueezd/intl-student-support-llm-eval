"""BM25 retrieval over the dated excerpt corpus (K1). Okapi BM25 with k1 and b from retrieval.yaml."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("a an the and or of to in on for at is are be it i my me you your we our this that with can "
           "do does did have has was were will would should could if as by from about how what when who "
           "not no so but im i'm".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.ids = list(docs)
        self.toks = [tokenize(docs[i]) for i in self.ids]
        self.k1, self.b = k1, b
        self.avgdl = sum(len(t) for t in self.toks) / max(len(self.toks), 1)
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, toks in zip(self.tf, self.toks):
            dl = len(toks)
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def top_k(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], self.ids[i]))[:k]
        return [(self.ids[i], sc[i]) for i in order]
