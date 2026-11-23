"""Stable person ids for face clustering, and the library's rules of who is the same person.

Two sections. The first serves the core ``/persons`` routes until lane K2 switches them: a person
is the set of faces sharing a ``person_id``; given the connected components of the face-similarity
graph and the ids already stored, :func:`assign_person_ids` decides every face's id and name so
that a re-run keeps ids, and a human decision (a name or a merge) is never overwritten.

The second holds run R1's rule for the library (``docs/research/face_identity_eval.md``): the
model, the two cosines, the reference-face limit, the quality gate, and the stable person key of
a group, a face's refused persons, and the choice of a face's person. Pure: no I/O.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from src.domain.claim_kinds import ClaimKind
from src.domain.claim_layers import split_claims


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence

    from src.domain.claims import Claim


# --- core persons until lane K2 ---------------------------------------------------------------------


def is_person_locked(source: Mapping[str, Any]) -> bool:
    """A face is locked once a person was named or merged; clusterers must not write it."""
    return bool(source.get('named_at') or source.get('merged_at'))


@dataclass(frozen=True)
class FaceState:
    face_id: str
    person_id: str | None
    person_name: str | None
    locked: bool


@dataclass(frozen=True)
class PersonWrite:
    face_id: str
    person_id: str
    person_name: str | None


@dataclass
class PersonAssignment:
    writes: list[PersonWrite] = field(default_factory=list)
    persons_total: int = 0
    persons_kept: int = 0
    persons_new: int = 0
    persons_retired: int = 0
    singletons: int = 0
    faces_locked: int = 0


def _units(
    faces: Sequence[FaceState], components: Sequence[Sequence[int]], min_faces: int
) -> list[list[int]]:
    """Components of at least ``min_faces`` stay whole; smaller ones become one-face units."""
    units: list[list[int]] = []
    for comp in components:
        if len(comp) >= min_faces:
            units.append(sorted(comp, key=lambda i: faces[i].face_id))
        else:
            units.extend([i] for i in comp)
    return units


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


def _claim_ids(
    faces: Sequence[FaceState], units: list[list[int]], keys: list[str]
) -> dict[int, str]:
    """Greedy: largest overlap between a unit and an existing id claims that id first."""
    cands: list[tuple[int, str, str, int]] = []
    for u, members in enumerate(units):
        votes = Counter(faces[i].person_id for i in members if faces[i].person_id)
        cands.extend((-cnt, pid, keys[u], u) for pid, cnt in votes.items() if pid)
    cands.sort()
    return _claim_greedy(((u, pid) for _, pid, _, u in cands), set())


def _names(faces: Sequence[FaceState]) -> dict[str, str]:
    votes: dict[str, Counter[str]] = {}
    for f in faces:
        if f.locked and f.person_id and f.person_name:
            votes.setdefault(f.person_id, Counter())[f.person_name] += 1
    return {pid: min(c, key=lambda n: (-c[n], n)) for pid, c in votes.items()}


def assign_person_ids(
    faces: Sequence[FaceState],
    components: Sequence[Sequence[int]],
    *,
    min_faces: int,
    mint: Callable[[], str],
) -> PersonAssignment:
    """Decide the person id and name of every face.

    ``components`` partition ``faces`` by index. Components below ``min_faces``
    split into one-face units, so every face ends up in a person. A unit keeps
    the existing id it overlaps most (ties: id ascending, then the unit's
    smallest face id); units with no candidate get a minted id. Locked faces
    are never written but still vote, so new faces of a named person join it.
    """
    units = _units(faces, components, min_faces)
    keys = [min(faces[i].face_id for i in members) for members in units]
    owner = _claim_ids(faces, units, keys)
    claimed = set(owner.values())
    existing = {f.person_id for f in faces if f.person_id}

    persons_new = 0
    for u in sorted((u for u in range(len(units)) if u not in owner), key=lambda u: keys[u]):
        pid = mint()
        while pid in existing or pid in claimed:
            pid = mint()
        owner[u] = pid
        claimed.add(pid)
        persons_new += 1

    names = _names(faces)
    out = PersonAssignment(persons_new=persons_new)
    final: dict[int, str] = {}
    for u, members in enumerate(units):
        target = owner[u]
        for i in members:
            f = faces[i]
            if f.locked and f.person_id:
                out.faces_locked += 1
                final[i] = f.person_id
                continue
            final[i] = target
            name = names.get(target)
            if (target, name) != (f.person_id, f.person_name):
                out.writes.append(PersonWrite(f.face_id, target, name))

    counts = Counter(final.values())
    out.persons_total = len(counts)
    out.singletons = sum(1 for c in counts.values() if c == 1)
    out.persons_kept = len(claimed & existing)
    out.persons_retired = len(existing - set(counts))
    return out


# --- the library's people (lane L-P1): run R1's rule -------------------------------------------------
# Every number is the one run R1 registered and scored on held-out identities
# (docs/research/face_identity_eval.md, decision at lines 6 and 183-185).

FACE_MODEL = 'arcface_w600k_r50'  # the model kept (note lines 6, 184)
AUTO_COSINE = 0.45  # automatic assignment at or above (note lines 16, 184)
REVIEW_COSINE = 0.30  # a "same person?" question from here up to AUTO_COSINE (note lines 16-17)
GROUPING_FLOOR = 0.45  # the merge floor of the batch grouping (note lines 15, 37)
REFERENCE_FACE_LIMIT = 10  # reference faces per person; 20 scored the same (note lines 38, 184-185)
MIN_PERSON_FACES = 3  # a group is a person from three faces (note lines 37-38)
GATE_MIN_DET_SCORE = 0.7  # the quality gate of faces that form a person (note lines 57-58)
GATE_MIN_SIDE_PX = 40  # longest box side in pixels, the same gate (note lines 57-58)
STABLE_OVERLAP = (1, 2)
"""A group keeps a previous person's key at a Jaccard overlap of at least 1/2 (the spec's stable
ids), compared in integers so 0.5 is exact."""

Band = Literal['accept', 'review', 'none']


def passes_gate(det_score: float, side_px: int | None) -> bool:
    """A face good enough to form or bridge a person (a face without a measured side is not)."""
    return det_score >= GATE_MIN_DET_SCORE and side_px is not None and side_px >= GATE_MIN_SIDE_PX


def band(score: float) -> Band:
    """What a face's best cosine to a person does: assign it, ask about it, or nothing. There is
    no margin band (note lines 16-17)."""
    if score >= AUTO_COSINE:
        return 'accept'
    if score >= REVIEW_COSINE:
        return 'review'
    return 'none'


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


def chain_end(person: int, merged: Mapping[int, int]) -> int:
    """The live end of a person's merge chain (``merged``: a person to the one it was merged
    into); a cycle stops where it closes."""
    seen = {person}
    while person in merged and merged[person] not in seen:
        person = merged[person]
        seen.add(person)
    return person


def refused_persons(claims: Sequence[Claim], merged: Mapping[int, int]) -> set[int]:
    """The persons (merge-chain ends) a face was rejected from: those whose newest live decision on
    the face is a ``face_rejected``, the rule :func:`src.domain.fold_face.fold_face` folds by (a
    later confirm of the same person lifts the refusal)."""
    newest: dict[int, Claim] = {}
    for claim in split_claims(claims).live:
        person = claim.subject.entity_key
        if claim.kind in (ClaimKind.FACE_CONFIRMED, ClaimKind.FACE_REJECTED) and person is not None:
            end = chain_end(person, merged)
            current = newest.get(end)
            if current is None or claim.order > current.order:
                newest[end] = claim
    return {p for p, c in newest.items() if c.kind is ClaimKind.FACE_REJECTED}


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
