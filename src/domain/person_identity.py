"""The library's rules of who is the same person (run R1, ``docs/research/face_identity_eval.md``).

The model, the two cosines, the reference-face limit, the quality gate, and the stable person key of
a group, a face's refused persons, and the choice of a face's person. Pure: no I/O.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.config.faces import FACE_SPACE_ENCODER
from src.domain.fold_face import face_decisions


if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Iterable, Mapping, Sequence

    from src.domain.claims import Claim


# --- the library's people (lane L-P1): run R1's rule -------------------------------------------------
# Every number is the one run R1 registered and scored on held-out identities
# (docs/research/face_identity_eval.md, decision at lines 6 and 183-185).

FACE_MODEL = FACE_SPACE_ENCODER[0]  # the model kept (note lines 6, 184): the catalogue's face space
AUTO_COSINE = 0.45  # automatic assignment at or above (note lines 16, 184)
REVIEW_COSINE = 0.30  # a "same person?" question from here up to AUTO_COSINE (note lines 16-17)
GROUPING_FLOOR = 0.45  # the merge floor of the batch grouping (note lines 15, 37)
REFERENCE_FACE_LIMIT = 10  # reference faces per person; 20 scored the same (note lines 38, 184-185)
MIN_PERSON_FACES = 3  # a group is a person from three faces (note lines 37-38)
PERSON_MERGE_COSINE = 0.50
"""Two persons of the grouping's first pass whose mean face vectors reach this cosine are one person
(the note's "Follow-up: a centroid pass over the persons": no wrong pair added on ``commons_faces``,
0.105 above the highest impostor pair)."""
GATE_MIN_DET_SCORE = 0.7  # the quality gate of faces that form a person (note lines 57-58)
GATE_MIN_SIDE_PX = 40  # longest box side in pixels, the same gate (note lines 57-58)
STABLE_OVERLAP = (1, 2)
"""A group keeps a previous person's key at a Jaccard overlap of at least 1/2 (the spec's stable
ids), compared in integers so 0.5 is exact."""

Band = Literal['accept', 'review', 'none']


def passes_gate(det_score: float | None, side_px: int | None) -> bool:
    """A face good enough to form or bridge a person (a face without a measured side is not). A face
    with no detection score is a person's own box: it passes the score test as confirmed, never by a
    score."""
    return (
        (det_score is None or det_score >= GATE_MIN_DET_SCORE)
        and side_px is not None
        and side_px >= GATE_MIN_SIDE_PX
    )


def shown_confidence(det_score: float | None) -> float | None:
    """The detector confidence a wire model serves for a face: its score, or ``None`` for a box a
    person drew (the detector gave it none, and none is made up)."""
    return det_score


def band(score: float) -> Band:
    """What a face's best cosine to a person does: assign it, ask about it, or nothing. There is
    no margin band (note lines 16-17)."""
    if score >= AUTO_COSINE:
        return 'accept'
    if score >= REVIEW_COSINE:
        return 'review'
    return 'none'


def _claim_greedy[U: Hashable, K: Hashable](
    ranked: Iterable[tuple[U, K]], claimed: set[K]
) -> dict[U, K]:
    """Walk ``(unit, key)`` candidates best first: a unit takes the first key nobody holds yet.
    ``claimed`` (keys held before the walk) grows with every key taken."""
    owner: dict[U, K] = {}
    for unit, key in ranked:
        if unit in owner or key in claimed:
            continue
        owner[unit] = key
        claimed.add(key)
    return owner


def _anchor_of(group: int, faces: Collection[int], anchors: Mapping[int, int]) -> int | None:
    found = {anchors[f] for f in faces if f in anchors}
    if len(found) > 1:
        msg = f'group {group} holds faces anchored to persons {sorted(found)}: the merge let two persons meet'
        raise ValueError(msg)
    return found.pop() if found else None


def stable_person_keys(
    groups: Mapping[int, Collection[int]],
    previous: Mapping[int, int],
    anchors: Mapping[int, int],
) -> dict[int, int | None]:
    """The person key of every group of face keys: an anchored group (a face a person confirmed,
    or a face of a person a person named or merged) is its anchor's person; otherwise the previous
    person (``previous``: face key to person key) with the largest Jaccard overlap keeps its key
    when the overlap is at least 1/2, greedily, largest first (ties: person key, then group);
    anything else is ``None``, a new person. A key held by an anchor is never taken by another
    group. The caller passes ``previous`` and ``anchors`` at the ends of their merge chains."""
    owner: dict[int, int | None] = {}
    claimed: set[int] = set()
    for group, faces in groups.items():
        anchor = _anchor_of(group, faces, anchors)
        if anchor is not None:
            owner[group] = anchor
            claimed.add(anchor)
    sizes: Counter[int] = Counter(previous.values())
    cands: list[tuple[float, int, int]] = []
    for group, faces in groups.items():
        if group in owner:
            continue
        overlap: Counter[int] = Counter(previous[f] for f in faces if f in previous)
        for person, inter in overlap.items():
            union = len(faces) + sizes[person] - inter
            num, den = STABLE_OVERLAP
            if inter * den >= num * union:
                cands.append((-inter / union, person, group))
    cands.sort()
    taken: dict[int, int] = _claim_greedy(((g, p) for _, p, g in cands), claimed)
    owner.update(taken)
    return {group: owner.get(group) for group in groups}


def group_members(labels: Sequence[int]) -> dict[int, list[int]]:
    """Row indexes by group label, each list ascending."""
    members: defaultdict[int, list[int]] = defaultdict(list)
    for row, label in enumerate(labels):
        members[int(label)].append(row)
    return dict(members)


def refused_persons(claims: Sequence[Claim], merged: Mapping[int, int]) -> set[int]:
    """The persons (merge-chain ends) a face was rejected from, by the fold's own rule
    (:func:`src.domain.fold_face.face_decisions`)."""
    return set(face_decisions(claims, merged).rejected)


@dataclass(frozen=True)
class FaceChoice:
    person: int
    score: float
    band: Band


def choose_persons(
    candidates: Iterable[tuple[int, int, float]],
    photo_of: Mapping[int, int],
    held: Collection[tuple[int, int]],
    refused: Mapping[int, Collection[int]],
) -> dict[int, FaceChoice]:
    """The person of each face from its ``(face, person, cosine)`` candidates, best cosine first
    (ties: face key, then person key): a face takes its best candidate in a band (``review`` or
    ``accept``) unless it refused that person or the person already holds a face of its photo
    (``held``: ``(photo, person)`` pairs, growing with each choice), so among faces of one photo
    only the best keeps a person (note line 18)."""
    taken = set(held)
    chosen: dict[int, FaceChoice] = {}
    for face, person, score in sorted(candidates, key=lambda c: (-c[2], c[0], c[1])):
        verdict = band(score)
        if face in chosen or verdict == 'none' or person in refused.get(face, ()):
            continue
        if (photo_of[face], person) in taken:
            continue
        chosen[face] = FaceChoice(person, score, verdict)
        taken.add((photo_of[face], person))
    return chosen
