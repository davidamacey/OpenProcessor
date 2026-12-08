"""The meaning rule: how a photo, or an event, scores against a meaning's phrases.

One place for the rule that chapter 5's build (lane L-C7b) and every reader share (INTERFACE section 12).
A meaning is a few plain phrases. A photo's score is the highest cosine between its frame vector and a
phrase vector; its contrast score is the highest cosine to a contrast phrase (none when there are none).
The photo matches when ``score >= photo threshold``, ``score > contrast score`` and every guard holds.
A utility meaning may also have a keep-out limit, at most its photo threshold: a photo that does not
match but scores at or above it is kept out of created outputs without being listed (:func:`kept_out`).
The photo threshold is fitted for precision (what a list shows), the keep-out limit for recall (what a
memory must never show); neither contrast nor guards apply to it, both only add precision.
The band may carry a text gate (``keep_out_text_min``): only a photo whose text was read and covers less
than that share of the frame is let out of it; a photo whose text was never read stays in the band.
A guard is a fact about the photo given as an input (detector class names and the share of the frame of
their largest box, the camera make, the text area, whether a face was found): nothing here reads a table.

Group mode judges an event: its score is the cosine of the L2-normalised mean vector of its photos
against the phrases; it matches when that reaches the group threshold and at least ``min_share`` of its
photos match alone (the guards already hold on those photos, they are the ``alone`` flags).

Thresholds are per model (``<model_key>@<version>``). A meaning with no entry for the library's model uses
the encoder's phrase floor and is called not measured; with no floor either it is not scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from numpy.typing import NDArray

ThresholdSource = Literal['measured', 'phrase_floor']
DataGuard = Literal['no_camera_make', 'text_area_min', 'no_faces']
"""The closed list of data guards a meaning may name."""


class PhotoScores(NamedTuple):
    """The best phrase cosine of each photo and, when the meaning has contrast phrases, its best
    contrast cosine."""

    score: NDArray[np.float32]
    contrast: NDArray[np.float32] | None


@dataclass(frozen=True)
class PhotoFacts:
    """What the guards look at for one photo; read by the caller, by photo key, in one batch."""

    class_names: frozenset[str]
    camera_make_empty: bool
    text_area: float
    has_faces: bool
    class_shares: Mapping[str, float] = field(default_factory=dict)
    """Per detector class name the largest share of the frame (0 to 1) one of its boxes covers."""
    text_read: bool = False
    """Whether the whole-photo text was read (the reader ran, whether or not it found lines); only then
    does a ``text_area`` of 0 mean "no text"."""


@dataclass(frozen=True)
class Guards:
    """A meaning's guards (``require_classes``, ``forbid_classes``, ``data_guards``, ``text_area_min``)."""

    require_classes: frozenset[str] = frozenset()
    forbid_classes: frozenset[str] = frozenset()
    data_guards: frozenset[str] = field(default_factory=frozenset)
    text_area_min: float | None = None
    require_class_min_share: float | None = None
    """With ``require_classes``: the class must be found in a box covering at least this share of the
    frame, so a tiny or hidden animal does not make a pet photo."""


@dataclass(frozen=True)
class Limits:
    """The cosines a meaning is judged by for one model, and where they came from."""

    photo: float
    group: float | None
    source: ThresholdSource
    keep_out: float | None = None
    keep_out_text_min: float | None = None
    """The text gate of the keep-out band (see :func:`kept_out`)."""


class GroupResult(NamedTuple):
    """An event against a group meaning."""

    score: float
    share: float
    matched: bool


def _unit(rows: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


def _best(vectors: NDArray[np.float32], phrases: NDArray[np.float32]) -> NDArray[np.float32]:
    return (_unit(vectors) @ _unit(phrases).T).max(axis=1)


def score_photos(
    vectors: NDArray[np.float32],
    phrases: NDArray[np.float32],
    contrast: NDArray[np.float32] | None = None,
) -> PhotoScores:
    """The score and the contrast score of each row of ``vectors`` (cosine, so length does not count)."""
    return PhotoScores(
        _best(vectors, phrases),
        None if contrast is None or len(contrast) == 0 else _best(vectors, contrast),
    )


def matches(
    scores: PhotoScores, threshold: float, guards_ok: NDArray[np.bool_] | None = None
) -> NDArray[np.bool_]:
    """Which photos match: at or above the threshold, strictly above the contrast score, guards held."""
    hit = scores.score >= threshold
    if scores.contrast is not None:
        hit &= scores.score > scores.contrast
    if guards_ok is not None:
        hit &= guards_ok
    return hit


def kept_out(
    scores: PhotoScores,
    keep_out: float,
    matched: NDArray[np.bool_],
    *,
    text_min: float | None = None,
    facts: Sequence[PhotoFacts] | None = None,
) -> NDArray[np.bool_]:
    """Which photos are kept out of created outputs without matching: at or above ``keep_out`` and not
    in ``matched``.

    With ``text_min`` (the text gate) a photo is let out of the band when its text was read and covers
    less than ``text_min`` of the frame. Fail closed: a photo whose text was never read, or every photo
    when ``facts`` is ``None``, keeps the plain band.
    """
    band = (scores.score >= keep_out) & ~matched
    if text_min is None or facts is None:
        return band
    freed = np.fromiter(
        (f.text_read and f.text_area < text_min for f in facts), dtype=bool, count=len(facts)
    )
    return band & ~freed


def guards_hold(guards: Guards, facts: Sequence[PhotoFacts]) -> NDArray[np.bool_]:
    """Whether each photo passes the guards: one of ``require_classes`` (when there are any) and none of
    ``forbid_classes``; then each named data guard."""
    held = np.ones(len(facts), dtype=bool)
    for i, f in enumerate(facts):
        held[i] = _holds(guards, f)
    return held


def _requirement_met(guards: Guards, f: PhotoFacts) -> bool:
    if guards.require_class_min_share is None:
        return bool(guards.require_classes & f.class_names)
    return any(
        f.class_shares.get(c, 0.0) >= guards.require_class_min_share for c in guards.require_classes
    )


def _holds(guards: Guards, f: PhotoFacts) -> bool:
    if guards.require_classes and not _requirement_met(guards, f):
        return False
    if guards.forbid_classes & f.class_names:
        return False
    named = guards.data_guards
    if 'no_camera_make' in named and not f.camera_make_empty:
        return False
    if 'no_faces' in named and f.has_faces:
        return False
    return not (
        'text_area_min' in named
        and (guards.text_area_min is None or f.text_area < guards.text_area_min)
    )


def group_matches(
    vectors: NDArray[np.float32],
    phrases: NDArray[np.float32],
    alone: NDArray[np.bool_] | Collection[bool],
    *,
    group_threshold: float,
    min_share: float,
) -> GroupResult:
    """An event's photos (``vectors``, one row each) against a group meaning; ``alone`` says which of
    them match by themselves (guards included)."""
    if len(vectors) == 0:
        return GroupResult(0.0, 0.0, matched=False)
    score = float(_best(vectors.mean(axis=0, keepdims=True), phrases)[0])
    share = float(np.mean(np.asarray(alone, dtype=bool)))
    return GroupResult(score, share, matched=score >= group_threshold and share >= min_share)


def resolve_limits(
    own: tuple[float, float | None] | None,
    *,
    floor: float | None,
    keep_out: float | None = None,
    keep_out_text_min: float | None = None,
) -> Limits | None:
    """The limits of a meaning for a model: its own ``(photo, group)`` entry when it has one (with its
    measured ``keep_out`` and the text gate of that band; a threshold under the encoder's phrase floor is
    raised to it: below the floor a match is noise, 5 percent of a real library matched "camping" at 0.145
    and 0.5 percent at the floor), else the encoder's phrase floor for both and no keep-out, else ``None`` (the
    meaning is not scored)."""
    if own is not None:
        raised = (
            own
            if floor is None
            else (max(own[0], floor), None if own[1] is None else max(own[1], floor))
        )
        return Limits(raised[0], raised[1], 'measured', keep_out, keep_out_text_min)
    if floor is None:
        return None
    return Limits(floor, floor, 'phrase_floor')


__all__ = [
    'DataGuard',
    'GroupResult',
    'Guards',
    'Limits',
    'PhotoFacts',
    'PhotoScores',
    'ThresholdSource',
    'group_matches',
    'guards_hold',
    'kept_out',
    'matches',
    'resolve_limits',
    'score_photos',
]
