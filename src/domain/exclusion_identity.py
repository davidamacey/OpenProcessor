"""A person whose faces carry little identity, and the sentence that says so.

Unrecognisable faces (blur, masks, profiles, tiny crops) collapse towards one place in the face space
(Chai et al., CVPR 2023, https://openaccess.thecvf.com/content/CVPR2023/html/Chai_Recognizability_Embedding_Enhancement_for_Very_Low-Resolution_Face_Recognition_and_Quality_CVPR_2023_paper.html).
The signal is the median cosine of the person's faces to that centre; a person whose median reaches the
limit (the 99th percentile of clean persons, fitted with the thresholds) gets a rule that finds more
look-alike photos than usual, so the rule's answer says so. The centre and the limit are per face model
(``src/config/exclusion_identity.json``, printed by ``library_eval_exclusion.py --fit``); a model with
no entry warns of nothing. Pure: numpy and the standard library.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np


_FILE: Final = Path(__file__).resolve().parents[1] / 'config' / 'exclusion_identity.json'

LOW_IDENTITY_NOTE: Final = (
    "This person's faces are hard to recognize, for example masked or blurred, so the rule may "
    'bring up more photos than usual for you to review.'
)


@dataclass(frozen=True)
class IdentityRule:
    """The unrecognisable centre of one face model and the median cosine from which to warn."""

    centre: np.ndarray
    limit: float


@cache
def _rules() -> dict[str, IdentityRule]:
    raw = json.loads(_FILE.read_text(encoding='utf-8'))
    return {
        model: IdentityRule(np.asarray(v['centre'], dtype=np.float32), float(v['limit']))
        for model, v in raw.items()
    }


def identity_rule_for(face_model: str) -> IdentityRule | None:
    """The rule of ``face_model``, or ``None`` when the model has no fitted entry."""
    return _rules().get(face_model)


def identity_signal(vectors: np.ndarray, centre: np.ndarray) -> float:
    """The median cosine of the unit vectors (one row each) to the unrecognisable ``centre``."""
    return float(np.median(vectors @ centre))


def low_identity_note(vectors: np.ndarray, rule: IdentityRule) -> str | None:
    """The sentence for a person with these faces, or ``None`` when they carry enough identity (or the
    person has no face vector yet)."""
    if len(vectors) == 0:
        return None
    return LOW_IDENTITY_NOTE if identity_signal(vectors, rule.centre) >= rule.limit else None
