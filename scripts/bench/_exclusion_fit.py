"""The numbers behind the exclusion fit (``library_eval_exclusion.py --fit``): persons and their centroids
from the fit half, junk detections as extra negatives, and the false exclusion per photo.

Scoring is the product's (:mod:`src.domain.exclusion_person_score`): one cosine to the centroid of the
person's faces, so the fit measures the rule the sweep runs. Pure numpy; no project, no stack.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import TYPE_CHECKING

import numpy as np

import scripts.bench.library_eval_people as people
import scripts.research.face_grouping.heldout as ho
from src.domain.exclusion_identity import identity_signal
from src.domain.exclusion_person_score import centre_scores, person_centre
from src.domain.exclusion_thresholds import SEED_LIMIT
from src.domain.person_identity import passes_gate


if TYPE_CHECKING:
    from pathlib import Path


LOW_DET_SCORE = 0.6
"""A face detected under this score is part of the unrecognisable centre (``exclusion_recall_2026-11-27``,
section 5, after Chai et al., CVPR 2023)."""
IDENTITY_QUANTILE = 0.99
"""The share of clean persons the warning for a low-identity person leaves alone."""
LIMIT_STEP = 0.01


@dataclass(frozen=True)
class Junk:
    """Detections of a set that holds no one of the fit identities (WIDER Face: crowds, blur, profiles).

    ``photo`` is the image of each face, ``recognisable`` whether it passes the product's quality gate,
    ``low_det`` whether its detection score is under :data:`LOW_DET_SCORE` (the faces whose mean is the
    unrecognisable centre)."""

    emb: np.ndarray
    photo: np.ndarray
    recognisable: np.ndarray
    low_det: np.ndarray
    n_photos: int


@dataclass(frozen=True)
class Library:
    """The persons of the fit half's library, their centroids and the new faces scored against them."""

    centres: np.ndarray
    person_identity: np.ndarray
    new_emb: np.ndarray
    new_identity: np.ndarray
    members: list[np.ndarray]


def load_junk(path: Path) -> Junk:
    """Every detection of a stored extraction with its image and its gate verdict."""
    z = np.load(path)
    emb = z['emb'].astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    photo = z['face_img']
    box = z['box']
    side = np.maximum(
        (box[:, 2] - box[:, 0]) * z['width'][photo], (box[:, 3] - box[:, 1]) * z['height'][photo]
    )
    ok = np.array([passes_gate(float(s), int(p)) for s, p in zip(z['score'], side, strict=True)])
    return Junk(emb, photo, ok, z['score'] < LOW_DET_SCORE, len(z['files']))


def library_of(f: people.Faces, seed: int, auto: float) -> Library | None:
    """The persons of the library share of ``f`` (grouped at ``auto``, as the product does) and
    the other faces as new; ``None`` when no group is a person."""
    codes = np.unique(f.identity, return_inverse=True)[1].astype(np.int64)
    perm = np.random.default_rng(seed).permutation(len(codes))
    cut = int(len(codes) * people.LIBRARY_SHARE)
    lib, new = np.sort(perm[:cut]), np.sort(perm[cut:])
    persons = ho.library_persons(f.emb[lib], codes[lib], auto)
    if not persons.members:
        return None
    faces = [f.emb[lib][m[:SEED_LIMIT]] for m in persons.members]
    centres = np.stack([person_centre(x) for x in faces])
    return Library(centres, persons.identity, f.emb[new], codes[new], faces)


def expected_false_photos(hits: np.ndarray, persons: int, rules: int) -> float:
    """Photos expected to be hidden by at least one of ``rules`` excluded persons drawn from ``persons``,
    given for each photo how many of the persons it clears (exact, no draws): a photo that clears ``h``
    persons is missed by a draw of ``rules`` only when all of them come from the other ``persons - h``."""
    drawn = min(rules, persons)
    total = comb(persons, drawn)
    return float(sum(1 - comb(persons - int(h), drawn) / total for h in hits))


def scores_of(centres: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """Cosine of every face (row of ``emb``) to every centre: faces by persons."""
    return np.stack([centre_scores(c, emb) for c in centres], axis=1)


def junk_hits(junk: Junk, scores: np.ndarray, t: float) -> np.ndarray:
    """For each junk photo, how many persons any of its faces scores at ``t`` or above (``scores``:
    junk faces by persons)."""
    cleared = np.zeros((junk.n_photos, scores.shape[1]), dtype=bool)
    np.logical_or.at(cleared, junk.photo, scores >= t)
    return np.asarray(cleared.sum(axis=1))


def library_hits(lib: Library, scores: np.ndarray, t: float) -> np.ndarray:
    """For each new face (a one-face photo), how many persons other than its own it scores at ``t`` or
    above (``scores``: new faces by persons)."""
    own = lib.new_identity[:, None] == lib.person_identity[None, :]
    return np.asarray(((scores >= t) & ~own).sum(axis=1))


def identity_limit(lib: Library, centre: np.ndarray) -> float:
    """The warning limit for a low-identity person: the :data:`IDENTITY_QUANTILE` of the persons' median
    cosine to the unrecognisable ``centre`` (clean persons), rounded up to :data:`LIMIT_STEP`."""
    signals = [identity_signal(x, centre) for x in lib.members]
    return float(np.ceil(np.quantile(signals, IDENTITY_QUANTILE) / LIMIT_STEP) * LIMIT_STEP)
