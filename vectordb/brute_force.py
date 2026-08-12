from __future__ import annotations
from typing import List, Tuple
import numpy as np

from .types import VectorItem
from .distances import DistFn


class BruteForce:
    """O(N*d) exact search — baseline, direct port of BruteForce in main.cpp."""

    def __init__(self):
        self.items: List[VectorItem] = []

    def insert(self, v: VectorItem) -> None:
        self.items.append(v)

    def knn(self, q: np.ndarray, k: int, dist: DistFn) -> List[Tuple[float, int]]:
        r = [(dist(q, v.emb), v.id) for v in self.items]
        r.sort(key=lambda x: x[0])
        return r[:k]

    def remove(self, item_id: int) -> None:
        self.items = [v for v in self.items if v.id != item_id]
