from __future__ import annotations
import heapq
from typing import List, Optional, Tuple
import numpy as np

from .types import VectorItem
from .distances import DistFn


class _KDNode:
    __slots__ = ("item", "left", "right")

    def __init__(self, item: VectorItem):
        self.item = item
        self.left: Optional["_KDNode"] = None
        self.right: Optional["_KDNode"] = None


class KDTree:
    """
    Binary space partitioning KD-Tree — direct port of KDTree in main.cpp.
    Splits cycle through dimensions as depth % dims. Pruning uses the
    "ball within hyperslab" check, same as the original.

    Note (same caveat as the C++ version): degrades toward brute-force
    behaviour in high dimensions (curse of dimensionality). Fine for the
    16D demo vectors, not meant for the 768D document embeddings.
    """

    def __init__(self, dims: int):
        self.dims = dims
        self.root: Optional[_KDNode] = None

    def _insert(self, node: Optional[_KDNode], v: VectorItem, depth: int) -> _KDNode:
        if node is None:
            return _KDNode(v)
        ax = depth % self.dims
        if v.emb[ax] < node.item.emb[ax]:
            node.left = self._insert(node.left, v, depth + 1)
        else:
            node.right = self._insert(node.right, v, depth + 1)
        return node

    def insert(self, v: VectorItem) -> None:
        self.root = self._insert(self.root, v, 0)

    def _knn(self, node: Optional[_KDNode], q: np.ndarray, k: int, depth: int,
             dist: DistFn, heap: List[Tuple[float, int]]) -> None:
        # heap is a max-heap (via negated distances) of size <= k, like the
        # C++ std::priority_queue<pair<float,int>> used in main.cpp
        if node is None:
            return
        dn = dist(q, node.item.emb)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, node.item.id))
            if len(heap) > k:
                heapq.heappop(heap)

        ax = depth % self.dims
        diff = q[ax] - node.item.emb[ax]
        closer, farther = (node.left, node.right) if diff < 0 else (node.right, node.left)
        self._knn(closer, q, k, depth + 1, dist, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, depth + 1, dist, heap)

    def knn(self, q: np.ndarray, k: int, dist: DistFn) -> List[Tuple[float, int]]:
        heap: List[Tuple[float, int]] = []
        self._knn(self.root, q, k, 0, dist, heap)
        r = [(-d, i) for d, i in heap]
        r.sort(key=lambda x: x[0])
        return r

    def rebuild(self, items: List[VectorItem]) -> None:
        self.root = None
        for v in items:
            self.insert(v)
