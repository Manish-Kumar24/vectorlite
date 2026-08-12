from __future__ import annotations
import threading
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .types import VectorItem
from .brute_force import BruteForce
from .hnsw import HNSW
from .distances import cosine


@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: np.ndarray


class DocumentDB:
    """HNSW (+ brute-force fallback for tiny sets) over real Ollama embeddings.
    Direct port of DocumentDB in main.cpp."""

    def __init__(self):
        self.store: Dict[int, DocItem] = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self._lock = threading.Lock()
        self._next_id = 1
        self._dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self._lock:
            if self._dims == 0:
                self._dims = len(emb)
            item = DocItem(self._next_id, title, text, np.array(emb, dtype=np.float32))
            self._next_id += 1
            self.store[item.id] = item
            vi = VectorItem(item.id, title, "doc", item.emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(self, q: List[float], k: int, max_dist: float = 0.7
               ) -> List[Tuple[float, DocItem]]:
        with self._lock:
            if not self.store:
                return []
            qv = np.array(q, dtype=np.float32)
            if len(self.store) < 10:
                raw = self.bf.knn(qv, k, cosine)
            else:
                raw = self.hnsw.knn(qv, k, 50, cosine)
            out = []
            for d, item_id in raw:
                item = self.store.get(item_id)
                if item is not None and d <= max_dist:
                    out.append((d, item))
            return out

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.bf.remove(item_id)
            return True

    def all(self) -> List[DocItem]:
        with self._lock:
            return list(self.store.values())

    def size(self) -> int:
        with self._lock:
            return len(self.store)

    def get_dims(self) -> int:
        return self._dims
