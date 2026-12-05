"""How near a face is to an excluded person: its cosine to the centroid of the person's faces.

The sweep and the new-face check used to score a face by its best cosine over every one of the
person's faces. Comparing one face with 20 to 200 of them clears a fixed cosine by chance
more often the more faces the person has, and a person whose own faces carry little identity (a group
of masked faces) attracts every blurred crop, ear and back of a head. The centroid is one comparison
per face: the unit mean of the person's unit vectors (``docs`` of the exclusion recall study,
``artifacts_local/research/exclusion_recall_2026-11-27.md`` section 5: at equal recall it hides about
a third fewer other photos than the best match).

Sub-centres (Deng et al., Sub-center ArcFace, ECCV 2020,
https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1445_ECCV_2020_paper.php) were measured on the
same data and not kept: at four sub-centres of five faces each the false rate at equal recall was 76
photos against the centroid's 34 of 1,480. The recognisability condition that goes with this score
(Chai et al., CVPR 2023, https://openaccess.thecvf.com/content/CVPR2023/html/Chai_Recognizability_Embedding_Enhancement_for_Very_Low-Resolution_Face_Recognition_and_Quality_CVPR_2023_paper.html)
is :func:`src.domain.exclusion_thresholds.evidence_for`. Pure: numpy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Mapping


def person_centre(vectors: np.ndarray) -> np.ndarray:
    """The unit centroid of the person's unit vectors (one row each).

    Raises:
        ValueError: no vector, or vectors that cancel out, so there is no direction to score against."""
    if len(vectors) == 0:
        msg = 'a person with no face vector has no center'
        raise ValueError(msg)
    mean = np.asarray(vectors, dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm < 1e-6:
        msg = 'the person faces cancel out: the centroid has no direction'
        raise ValueError(msg)
    return np.asarray(mean / norm, dtype=np.float32)


def centre_scores(centre: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """The cosine of each unit vector (one row each) to the person's centre."""
    return np.asarray(vectors @ centre, dtype=np.float32)


def scores_at_or_above(
    centre: np.ndarray, faces: Mapping[int, np.ndarray], floor: float
) -> dict[int, float]:
    """The cosine to the person's centre of each face (key to unit vector) that scores ``floor`` or more."""
    if not faces:
        return {}
    keys = sorted(faces)
    cosines = centre_scores(centre, np.stack([faces[k] for k in keys]))
    return {k: float(c) for k, c in zip(keys, cosines, strict=True) if c >= floor}
