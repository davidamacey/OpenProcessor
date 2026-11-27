"""The cosine thresholds of the person-rule recall (``20_p2b_curate.md`` section 2.4), per face model,
and the pure rules that turn a face's cosine to the person into a candidate.

``t_exclude`` is the cosine (to the centroid of the person's faces, :mod:`.exclusion_person_score`) at
or above which a recognisable face counts as the excluded person for the sweep and for a new face;
``t_strict`` is the higher cosine a face that fails the quality gate needs, because such a face is not
recognisable and its cosine alone is weak evidence (Chai et al., CVPR 2023, recognisability);
``context_margin`` is how far below ``t_exclude`` a face still counts when the person is in a photo
taken close by. All are fitted on training identities and junk detections only and are valid for one
face model: a vector of another model is not comparable, so a model with no entry here is refused by
name, never given a borrowed number. The values are not guesses: add a model's entry from the fit's
printout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config.faces import FACE_SPACE_ENCODER


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence


CONTEXT_WINDOW_S: Final = 600
"""A face in the question band counts when the person is in a photo taken this many seconds
(10 minutes) before or after."""
SEED_LIMIT: Final = 200
"""A person with at most this many faces seeds the sweep with all of them; one with more seeds it
with its prototypes and the best-detected of the rest."""
PROTOTYPE_SEEDS: Final = 8
NEIGHBOURS_PER_SEED: Final = 200

Evidence = Literal['face', 'context']


@dataclass(frozen=True)
class Thresholds:
    t_exclude: float
    context_margin: float
    t_strict: float

    def __post_init__(self) -> None:
        if self.t_strict < self.t_exclude:
            msg = f'the strict cosine {self.t_strict} is below t_exclude {self.t_exclude}'
            raise ValueError(msg)
        if self.context_margin < 0:
            msg = f'the context margin is not below zero: {self.context_margin}'
            raise ValueError(msg)

    @property
    def floor(self) -> float:
        """The lowest cosine a face can have and still be a candidate (the context band's bottom)."""
        return self.t_exclude - self.context_margin


class NoThresholdsError(LookupError):
    """No fitted pair for this face model."""

    def __init__(self, face_model: str) -> None:
        super().__init__(
            f'no fitted exclusion thresholds for face model {face_model!r}: fit them with '
            'library_eval_exclusion.py --fit and add the entry to FITTED'
        )
        self.face_model = face_model


# One line per face model, from the printout of
#   .venv/bin/python -I scripts/bench/library_eval_exclusion.py --fit --face-model <name> \
#       --set lfw=<lfw.npz> --junk <widerface.npz> --seed 0
# Key: the face space's ``model_key``, the name the fit takes as ``--face-model``.
# arcface_w600k_r50: LFW (6,806 faces, 2,873 identities in the fit half, 218 persons; accept cosine
# 0.35) with the 20,269 WIDER Face detections of 3,226 images as junk negatives. t_exclude 0.26: the
# floor 0.22 hides 253 of 6,629 photos (0.038, upper bound 0.042) by a union of 34 persons and the
# recall at 0.26 is 1,424 of 1,428; t_strict 0.39: the first cosine above the best score (0.387) of any
# unrecognisable junk face to any person. The commons set is left out on the coordinator's ruling: its
# identity labels are noisy. The earlier max-cosine fit is in
# artifacts_local/reports/lanes/c5-l-b4/fit_investigation.md.
FITTED: Final[dict[str, Thresholds]] = {
    FACE_SPACE_ENCODER[0]: Thresholds(t_exclude=0.26, context_margin=0.04, t_strict=0.39),
}


def thresholds_for(face_model: str) -> Thresholds:
    """The fitted pair of ``face_model``.

    Raises:
        NoThresholdsError: the model has no entry in :data:`FITTED`."""
    found = FITTED.get(face_model)
    if found is None:
        raise NoThresholdsError(face_model)
    return found


def evidence_for(score: float, thresholds: Thresholds, *, recognisable: bool) -> Evidence | None:
    """What a face of this cosine to the person's centre can be: ``face`` at ``t_exclude`` or above when
    the face is recognisable (passes the quality gate), at ``t_strict`` or above when it is not,
    ``context`` in the band below (a candidate only with the person close by in time), else nothing."""
    if score >= (thresholds.t_exclude if recognisable else thresholds.t_strict):
        return 'face'
    if score >= thresholds.floor:
        return 'context'
    return None


def audit_numbers(thresholds: Thresholds) -> dict[str, float]:
    """The numbers an audit row records, by name."""
    return {
        't_exclude': thresholds.t_exclude,
        'context_margin': thresholds.context_margin,
        't_strict': thresholds.t_strict,
    }


def choose_seeds(by_quality: Sequence[int], prototypes: Sequence[int]) -> list[int]:
    """The faces a sweep searches from: all of the person's faces up to :data:`SEED_LIMIT`, else the
    first :data:`PROTOTYPE_SEEDS` prototypes and the best detected of the rest. ``by_quality`` is the
    person's faces best first (one more than the limit is enough to tell)."""
    if len(by_quality) <= SEED_LIMIT:
        return list(by_quality)
    chosen = list(dict.fromkeys(prototypes[:PROTOTYPE_SEEDS]))
    for face in by_quality:
        if len(chosen) == SEED_LIMIT:
            break
        if face not in chosen:
            chosen.append(face)
    return chosen


@dataclass(frozen=True)
class Candidate:
    photo_key: int
    face_key: int
    evidence: Evidence
    score: float


def candidate_rows(
    scores: Mapping[int, float],
    photo_of: Mapping[int, int],
    refused: Collection[int],
    near: Collection[int],
    recognisable: Collection[int],
    thresholds: Thresholds,
) -> list[Candidate]:
    """The candidates among faces with their cosine to the person's centre (``scores``), in face-key
    order: a face the person was refused (``refused``) or that is gone (no photo in ``photo_of``) is left
    out, a face that is not among the ``recognisable`` ones needs ``t_strict``, and a face in the context
    band stays only when its photo is one of ``near`` (a photo taken close to one of the person's own)."""
    out = []
    for face, score in sorted(scores.items()):
        photo = photo_of.get(face)
        evidence = evidence_for(score, thresholds, recognisable=face in recognisable)
        if photo is None or face in refused or evidence is None:
            continue
        if evidence == 'context' and photo not in near:
            continue
        out.append(Candidate(photo, face, evidence, score))
    return out
