"""
Distance metrics — direct port of the C++ euclidean / cosine / manhattan
functions in main.cpp.

Note: like the original C++, `cosine()` returns a *distance*
(1 - cosine_similarity), not a similarity score. Smaller = closer.
"""
from __future__ import annotations
import numpy as np
from typing import Callable

DistFn = Callable[[np.ndarray, np.ndarray], float]


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    dot = float(np.dot(a, b))
    return 1.0 - dot / (np.sqrt(na) * np.sqrt(nb))


def manhattan(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a - b)))


def get_dist_fn(name: str) -> DistFn:
    if name == "cosine":
        return cosine
    if name == "manhattan":
        return manhattan
    return euclidean
