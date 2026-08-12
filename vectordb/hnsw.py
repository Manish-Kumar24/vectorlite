from __future__ import annotations
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .types import VectorItem
from .distances import DistFn


@dataclass
class _Node:
    item: VectorItem
    max_lyr: int
    nbrs: List[List[int]]  # nbrs[layer] = list of neighbor ids


class HNSW:
    """
    Hierarchical Navigable Small World graph — direct port of the HNSW
    class in main.cpp. Same construction/search logic:

    - randLevel() draws an exponential-ish max layer per node
    - insert() descends greedily from the top layer to find an entry
      point, then does a bounded beam search + neighbor selection/pruning
      at every layer from min(topLayer, lvl) down to 0
    - knn() does the same greedy descent, then a wider beam search at
      layer 0
    """

    def __init__(self, m: int = 16, ef_build: int = 200, seed: int = 42):
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(float(m))
        self.top_layer = -1
        self.entry_pt = -1
        self.G: Dict[int, _Node] = {}
        self._rng = random.Random(seed)

    def _rand_level(self) -> int:
        u = self._rng.random()
        # avoid log(0)
        u = max(u, 1e-12)
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(self, q, ep: int, ef: int, lyr: int, dist: DistFn
                       ) -> List[Tuple[float, int]]:
        vis = {ep}
        d0 = dist(q, self.G[ep].item.emb)
        cands: List[Tuple[float, int]] = [(d0, ep)]          # min-heap
        found: List[Tuple[float, int]] = [(-d0, ep)]          # bounded max-heap (negated)
        heapq.heapify(cands)
        heapq.heapify(found)

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = self.G.get(cid)
            if node is None or lyr >= len(node.nbrs):
                continue
            for nid in node.nbrs[lyr]:
                if nid in vis or nid not in self.G:
                    continue
                vis.add(nid)
                nd = dist(q, self.G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        res = [(-d, i) for d, i in found]
        res.sort(key=lambda x: x[0])
        return res

    @staticmethod
    def _select_nbrs(cands: List[Tuple[float, int]], max_m: int) -> List[int]:
        return [cid for _, cid in cands[:max_m]]

    def insert(self, item: VectorItem, dist: DistFn) -> None:
        node_id = item.id
        lvl = self._rand_level()
        self.G[node_id] = _Node(item, lvl, [[] for _ in range(lvl + 1)])

        if self.entry_pt == -1:
            self.entry_pt = node_id
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.G[ep].nbrs):
                w = self._search_layer(item.emb, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            w = self._search_layer(item.emb, ep, self.ef_build, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(w, max_m)
            self.G[node_id].nbrs[lc] = sel

            for nid in sel:
                nb_node = self.G.get(nid)
                if nb_node is None:
                    continue
                if len(nb_node.nbrs) <= lc:
                    nb_node.nbrs.extend([] for _ in range(lc + 1 - len(nb_node.nbrs)))
                conn = nb_node.nbrs[lc]
                conn.append(node_id)
                if len(conn) > max_m:
                    ds = sorted(
                        (dist(nb_node.item.emb, self.G[c].item.emb), c)
                        for c in conn if c in self.G
                    )
                    nb_node.nbrs[lc] = [c for _, c in ds[:max_m]]

            if w:
                ep = w[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = node_id

    def knn(self, q, k: int, ef: int, dist: DistFn) -> List[Tuple[float, int]]:
        if self.entry_pt == -1:
            return []
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.G[ep].nbrs):
                w = self._search_layer(q, ep, 1, lc, dist)
                if w:
                    ep = w[0][1]
        w = self._search_layer(q, ep, max(ef, k), 0, dist)
        return w[:k]

    def remove(self, node_id: int) -> None:
        if node_id not in self.G:
            return
        for nd in self.G.values():
            for layer in nd.nbrs:
                if node_id in layer:
                    layer[:] = [x for x in layer if x != node_id]
        if self.entry_pt == node_id:
            self.entry_pt = -1
            for nid in self.G:
                if nid != node_id:
                    self.entry_pt = nid
                    break
        del self.G[node_id]

    def get_info(self) -> dict:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes = []
        edges = []
        for node_id, nd in self.G.items():
            nodes.append({
                "id": node_id, "metadata": nd.item.metadata,
                "category": nd.item.category, "maxLyr": nd.max_lyr,
            })
            for lc in range(0, min(nd.max_lyr, max_l - 1) + 1):
                nodes_per_layer[lc] += 1
                if lc < len(nd.nbrs):
                    for nid in nd.nbrs[lc]:
                        if node_id < nid:
                            edges_per_layer[lc] += 1
                            edges.append({"src": node_id, "dst": nid, "lyr": lc})
        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges,
        }

    def size(self) -> int:
        return len(self.G)
