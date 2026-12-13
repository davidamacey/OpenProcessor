"""Real public embeddings, replicated with small noise, as the vectors of a seeded project (plan 18, section 5.3).

The source is the output of ``scripts/bench/vectordb/export_embeddings.py``: ``vectors.f32.npy`` of L2-normalised
image embeddings of a pinned public COCO set (whole frames and box crops). A project holds millions of vectors,
so each item takes one real vector (:func:`seed_plan.base_vector`) plus noise of a fixed relative norm, never a
small pool repeated unchanged. Nothing here is synthetic: a file that is not a pool of unit-norm real vectors
(too small, wrong width, a non-finite value, norms off 1) is refused, so a quality claim is never made on
random data. The noise is drawn per block from ``(seed, first item)``, so a block is the same in any order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

from scripts.bench.sqlaudit import seed_plan as plan


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

FILE_NAME: Final = 'vectors.f32.npy'
NORM_TOLERANCE: Final = 0.02
CHECKED_ROWS: Final = 4096
"""Rows whose norm is checked (an evenly spaced sample): the whole file is not read to refuse a bad one."""
BLOCK: Final = 5_000


class RealVectorError(RuntimeError):
    """The embeddings are missing or are not a pool of real unit vectors; the message says what to export."""


class RealVectors:
    """A pool of real embeddings, memory-mapped."""

    def __init__(self, directory: Path, dim: int) -> None:
        path = directory / FILE_NAME
        if not path.is_file():
            raise RealVectorError(
                f'no {path}: export real embeddings first (scripts/bench/vectordb/export_embeddings.py); '
                'a seeded project never uses synthetic vectors'
            )
        pool = np.load(path, mmap_mode='r')
        self.pool = check_pool(pool, dim)
        self.dim = dim

    @property
    def size(self) -> int:
        return int(self.pool.shape[0])

    def block(self, items: Sequence[int], salt: int = 0) -> np.ndarray:
        """The vectors of ``items`` (item numbers), each a noisy copy of its real vector, unit norm."""
        return noisy_block(self.pool, items, salt)

    def literals(self, items: Sequence[int], salt: int = 0) -> Iterator[str]:
        """pgvector text forms of :meth:`block`, one per item."""
        for row in self.block(items, salt):
            yield vector_text(row)


def check_pool(pool: np.ndarray, dim: int) -> np.ndarray:
    """``pool`` when it is a 2-D float array of real unit vectors of width ``dim``; else :class:`RealVectorError`."""
    if pool.ndim != 2 or pool.shape[1] != dim:
        raise RealVectorError(
            f'the embeddings have shape {pool.shape}, the space has {dim} dimensions'
        )
    if pool.shape[0] < plan.MIN_POOL:
        raise RealVectorError(
            f'{pool.shape[0]} real vectors is a small repeated pool (at least {plan.MIN_POOL} needed)'
        )
    rows = np.linspace(0, pool.shape[0] - 1, num=min(CHECKED_ROWS, pool.shape[0])).astype(int)
    sample = np.asarray(pool[rows], dtype=np.float32)
    if not np.isfinite(sample).all():
        raise RealVectorError('the embeddings hold a value that is not a finite number')
    norms = np.linalg.norm(sample, axis=1)
    if np.abs(norms - 1.0).max() > NORM_TOLERANCE:
        raise RealVectorError(
            'the embeddings are not L2-normalised (norms off 1): not the export of real vectors'
        )
    if np.unique(sample, axis=0).shape[0] < sample.shape[0] // 2:
        raise RealVectorError(
            'half of the sampled embeddings are equal: not a pool of real vectors'
        )
    return pool


def noisy_block(pool: np.ndarray, items: Sequence[int], salt: int = 0) -> np.ndarray:
    """Each item's real vector plus Gaussian noise of norm ``noise_norm(item)``, normalised again (float32)."""
    count = len(items)
    dim = pool.shape[1]
    base = np.asarray(pool[[plan.base_vector(i, pool.shape[0]) for i in items]], dtype=np.float32)
    rng = np.random.default_rng([plan.SEED, salt, int(items[0]) if count else 0])
    noise = rng.standard_normal((count, dim), dtype=np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    scale = np.asarray([plan.noise_norm(i) for i in items], dtype=np.float32)[:, None]
    out: np.ndarray = base + noise * scale
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def vector_text(row: np.ndarray) -> str:
    """pgvector's text form of one vector (4 decimals, as ``halfvec`` keeps about 3 digits)."""
    return '[' + ','.join(f'{x:.4f}' for x in row.tolist()) + ']'


def literals_for(vectors: RealVectors, items: Sequence[int], salt: int = 0) -> Iterator[str]:
    """:meth:`RealVectors.literals` in blocks of :data:`BLOCK`, so a project's worth never sits in memory at once."""
    for start in range(0, len(items), BLOCK):
        yield from vectors.literals(items[start : start + BLOCK], salt)
