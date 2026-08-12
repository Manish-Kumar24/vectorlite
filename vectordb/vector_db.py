from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .types import VectorItem
from .brute_force import BruteForce
from .kdtree import KDTree
from .hnsw import HNSW
from .distances import get_dist_fn


@dataclass
class Hit:
    id: int
    meta: str
    cat: str
    emb: np.ndarray
    dist: float


@dataclass
class SearchOut:
    hits: List[Hit]
    us: int
    algo: str
    metric: str


@dataclass
class BenchOut:
    bf_us: int
    kd_us: int
    hnsw_us: int
    n: int


class VectorDB:
    """Unified interface over BruteForce / KDTree / HNSW — port of VectorDB in main.cpp."""

    def __init__(self, dims: int):
        self.dims = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self._lock = threading.Lock()
        self._next_id = 1

    def insert(self, meta: str, cat: str, emb: List[float], dist) -> int:
        with self._lock:
            v = VectorItem(self._next_id, meta, cat, np.array(emb, dtype=np.float32))
            self._next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist)
            return v.id

    def remove(self, item_id: int) -> bool:
        with self._lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.bf.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, q: List[float], k: int, metric: str, algo: str) -> SearchOut:
        with self._lock:
            dfn = get_dist_fn(metric)
            qv = np.array(q, dtype=np.float32)
            t0 = time.perf_counter()

            if algo == "bruteforce":
                raw = self.bf.knn(qv, k, dfn)
            elif algo == "kdtree":
                raw = self.kdt.knn(qv, k, dfn)
            else:
                raw = self.hnsw.knn(qv, k, 50, dfn)

            us = int((time.perf_counter() - t0) * 1_000_000)

            hits = []
            for d, item_id in raw:
                v = self.store.get(item_id)
                if v is not None:
                    hits.append(Hit(item_id, v.metadata, v.category, v.emb, float(d)))
            return SearchOut(hits, us, algo, metric)

    def benchmark(self, q: List[float], k: int, metric: str) -> BenchOut:
        with self._lock:
            dfn = get_dist_fn(metric)
            qv = np.array(q, dtype=np.float32)

            def timed(fn):
                t0 = time.perf_counter()
                fn()
                return int((time.perf_counter() - t0) * 1_000_000)

            bf_us = timed(lambda: self.bf.knn(qv, k, dfn))
            kd_us = timed(lambda: self.kdt.knn(qv, k, dfn))
            hnsw_us = timed(lambda: self.hnsw.knn(qv, k, 50, dfn))
            return BenchOut(bf_us, kd_us, hnsw_us, len(self.store))

    def all(self) -> List[VectorItem]:
        with self._lock:
            return list(self.store.values())

    def hnsw_info(self) -> dict:
        with self._lock:
            return self.hnsw.get_info()

    def size(self) -> int:
        with self._lock:
            return len(self.store)
