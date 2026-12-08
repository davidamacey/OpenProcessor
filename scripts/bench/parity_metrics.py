"""Pure metrics the cluster and box benches share: box matching and IoU, cosine rows and clustering
agreement (ARI, purity).

Every function takes plain numpy arrays or lists and returns plain numbers, so a synthetic fixture pins
each one down. Nothing here touches the network or disk.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

MATCH_IOU = 0.5


# ---------------------------------------------------------------- boxes


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix of two ``(n, 4)`` / ``(m, 4)`` arrays of ``x1, y1, x2, y2`` boxes."""
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    lt = np.maximum(a64[:, None, :2], b64[None, :, :2])
    rb = np.minimum(a64[:, None, 2:], b64[None, :, 2:])
    inter = np.clip(rb - lt, 0.0, None).prod(axis=2)
    area_a = np.clip(a64[:, 2:] - a64[:, :2], 0.0, None).prod(axis=1)
    area_b = np.clip(b64[:, 2:] - b64[:, :2], 0.0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    result: np.ndarray = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return result


def match_boxes(
    ref_boxes: np.ndarray,
    ref_cls: Sequence[str] | np.ndarray,
    cand_boxes: np.ndarray,
    cand_cls: Sequence[str] | np.ndarray,
    min_iou: float = MATCH_IOU,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy one-to-one matching, best IoU first, only within the same class name.

    Returns ``(pairs, unmatched_ref, unmatched_cand)`` as indices into the inputs.
    """
    if len(ref_boxes) == 0 or len(cand_boxes) == 0:
        return [], list(range(len(ref_boxes))), list(range(len(cand_boxes)))
    iou = box_iou(ref_boxes, cand_boxes)
    same = np.asarray(ref_cls)[:, None] == np.asarray(cand_cls)[None, :]
    iou = np.where(same, iou, 0.0)
    ri, ci = np.nonzero(iou >= min_iou)
    order = np.lexsort((ci, ri, -iou[ri, ci]))
    used_r: set[int] = set()
    used_c: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for k in order:
        r, c = int(ri[k]), int(ci[k])
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        pairs.append((r, c))
    miss_ref = [i for i in range(len(ref_boxes)) if i not in used_r]
    miss_cand = [i for i in range(len(cand_boxes)) if i not in used_c]
    return sorted(pairs), miss_ref, miss_cand


def _group(images: np.ndarray) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(images.tolist()):
        groups[name].append(i)
    return groups


# ---------------------------------------------------------------- vectors


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity of two ``(n, d)`` arrays (computed in float64)."""
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1)
    return np.divide((a64 * b64).sum(axis=1), denom, out=np.zeros(len(a64)), where=denom > 0)


# ---------------------------------------------------------------- clusters


def _contingency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    return table


def _comb2(x: np.ndarray | int) -> Any:
    return x * (x - 1) / 2


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two labellings (invariant to label renaming)."""
    table = _contingency(a, b)
    n = int(table.sum())
    sum_cells = float(_comb2(table).sum())
    sum_a = float(_comb2(table.sum(axis=1)).sum())
    sum_b = float(_comb2(table.sum(axis=0)).sum())
    expected = sum_a * sum_b / _comb2(n) if n > 1 else 0.0
    maximum = (sum_a + sum_b) / 2
    return 1.0 if maximum == expected else (sum_cells - expected) / (maximum - expected)


def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def purity(labels: np.ndarray, truth: np.ndarray) -> float:
    """Size-weighted share of each cluster's modal ground-truth class."""
    if len(labels) == 0:
        return 0.0
    table = _contingency(labels, truth)
    return float(table.max(axis=1).sum() / table.sum())


# ---------------------------------------------------------------- strings
