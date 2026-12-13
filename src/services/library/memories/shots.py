"""A candidate's eligible photos as the choice reads them: the pool, then one :class:`Shot` each.

The pool of a candidate is read only through the eligibility conjuncts of
:mod:`src.services.library.memories.eligibility` (``eligible_members``, ``photos_in_ranges``,
``person_photos``), so no photo reaches a score or a selection that a rule removes. A photo a person took
out of a stored memory (a live ``member_removed`` claim) is left out of its pool, so a rebuild never
chooses it again, not even as the cover.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.db.repos import (
    claims as claims_repo,
    embedding_spaces,
    library_memory_person_reads as person_reads,
    library_memory_reads as reads,
    theme_reads,
    vector_stream,
)
from src.domain.embedding_spaces import Target
from src.domain.fold_entity import fold_membership
from src.domain.fold_gallery_state import EdgeView
from src.domain.memory_scoring import QualityWeights, photo_quality, prominence, sharpness_quality
from src.domain.memory_selection import Rect, Shot
from src.domain.photo_look import NEUTRAL, look_scores
from src.services.library import culling_profile, expressions_access
from src.services.library.memories.candidate_types import MAX_POOL, Candidate


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.photo_look import LookModel
    from src.schemas.curation.memories_profile import MemoriesProfileBody
    from src.services.library.memories.eligibility import Eligibility

CHUNK = 2_000


@dataclass(frozen=True)
class Pool:
    """The shots of a candidate and the people in them (by person key)."""

    shots: tuple[Shot, ...]
    people: Mapping[int, reads.PersonInPhoto]
    frame_space: str | None = None
    """The key of the frame space the shots' vectors are from (``None``: the library has none)."""


async def pool_keys(
    session: AsyncSession, project: uuid.UUID, c: Candidate, e: Eligibility
) -> list[int]:
    """The eligible photos a candidate is made from, oldest first, at most :data:`MAX_POOL`."""
    if c.scope is not None and c.entity_key is not None:
        return await theme_reads.scoped_photos(
            session,
            project,
            c.entity_key,
            person_key=c.scope.person_key,
            place=c.scope.place,
            where=e.where,
            params=e.params,
            limit=MAX_POOL,
        )
    if c.entity_key is not None:
        rows = await reads.eligible_members(
            session, project, [c.entity_key, *c.joined], e.where, e.params, MAX_POOL
        )
        return sorted({photo for _entity, photo in rows})
    if c.person_key is not None:
        return await person_reads.person_photos(
            session, project, c.person_key, e.where, e.params, MAX_POOL
        )
    return await reads.photos_in_ranges(session, project, c.ranges, e.where, e.params, MAX_POOL)


async def featured_photos(
    session: AsyncSession, project: uuid.UUID, c: Candidate, e: Eligibility
) -> frozenset[int] | None:
    """The eligible photos of the standout events of a month memory (``Candidate.featured_entities``), empty
    for a month with none; ``None`` for a candidate that is chosen from all its photos."""
    if c.featured_entities is None:
        return None
    if not c.featured_entities:
        return frozenset()
    rows = await reads.eligible_members(
        session, project, list(c.featured_entities), e.where, e.params, MAX_POOL
    )
    return frozenset(photo for _entity, photo in rows)


async def removed_by_person(
    session: AsyncSession, entity_key: int, photo_keys: Sequence[int]
) -> set[int]:
    """The photos of ``photo_keys`` a person took out of the memory: the fold of the pair's member
    claims against a machine edge says "not a member"."""
    gone: set[int] = set()
    for start in range(0, len(photo_keys), CHUNK):
        part = photo_keys[start : start + CHUNK]
        pairs = [(entity_key, p) for p in part]
        found = await claims_repo.load_member_claims(session, pairs)
        gone.update(
            p
            for (_e, p), claims in found.items()
            if claims
            and fold_membership(entity_key, p, claims, EdgeView(entity_key, 'machine', None))
            is None
        )
    return gone


def _importance(person: reads.PersonInPhoto, important_from: int) -> float:
    """0 for an unnamed person, else the share of the "important" photo count, at most 1."""
    if person.name is None:
        return 0.0
    return min(1.0, person.photo_count / max(important_from, 1))


async def _vectors(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> tuple[str | None, dict[int, np.ndarray]]:
    """The key of the library's frame space and the unit frame vectors of the photos that have one (no
    space and no vectors when the library has no frame space)."""
    space = await embedding_spaces.get_primary_space(session, project, Target.FRAME)
    if space is None:
        return None, {}
    found = await vector_stream.read_vectors_by_keys(
        session, project, table=space.vector_table, dim=space.dim, keys=keys
    )
    out: dict[int, np.ndarray] = {}
    for key, vec in found.items():
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            out[key] = (vec / norm).astype(np.float32)
    return space.space_key, out


def _smile_share(trait: reads.FaceTraits | None) -> float:
    """Smiling over judged main faces; 0 for a photo with no row or no judged face."""
    if trait is None or trait.judged_faces <= 0:
        return 0.0
    return trait.smiling_faces / trait.judged_faces


def _looks(vectors: Mapping[int, np.ndarray], look: LookModel | None) -> dict[int, float]:
    """The look score of each photo that has a vector (none without a model)."""
    if look is None or not vectors:
        return {}
    keys = sorted(vectors)
    scores = look_scores(np.stack([vectors[k] for k in keys]), look)
    return {k: float(s) for k, s in zip(keys, scores, strict=True)}


def _faces(people: Sequence[reads.PersonInPhoto]) -> tuple[Rect, ...]:
    return tuple((p.x1, p.y1, p.x2, p.y2) for p in people)


async def shots_of(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    e: Eligibility,
    profile: MemoriesProfileBody,
    look: LookModel | None = None,
) -> Pool:
    """One :class:`Shot` per photo of ``keys``: its quality (sharpness against the culling profile's blur
    limit, how much its faces show, heart and pick), its weight (less under a show-less rule), its people,
    face boxes and frame vector (``None`` for a photo with none: the memory's choice leaves it out). With a
    ``look`` model each shot that has a vector also carries its zero-shot look score, and the score is
    part of its quality."""
    if not keys:
        return Pool((), {})
    blur = await culling_profile.blur_limit(session, project)
    n = profile.selection
    weights = QualityWeights(
        n.quality_sharpness,
        n.quality_prominence,
        n.quality_favourite,
        n.quality_pick,
        n.quality_look,
        n.quality_smile,
    )
    facts = {f.photo_key: f for f in await reads.photo_facts(session, project, keys)}
    weight_of = await reads.photo_weights(session, project, e.weight_sql, e.params, keys)
    by_photo: dict[int, list[reads.PersonInPhoto]] = {}
    people: dict[int, reads.PersonInPhoto] = {}
    for row in await reads.people_of_photos(session, project, keys):
        by_photo.setdefault(row.photo_key, []).append(row)
        people[row.person_key] = row
    traits = (
        {t.photo_key: t for t in await reads.face_traits(session, project, keys)}
        if await expressions_access.served(session, project)
        else {}
    )
    frame_space, vectors = await _vectors(session, project, keys)
    looks = _looks(vectors, look)
    shots: list[Shot] = []
    for key in keys:
        f = facts.get(key)
        if f is None:
            continue
        here = by_photo.get(key, [])
        share = max((_importance(p, profile.minimums.person_photos) for p in here), default=0.0)
        sharp = sharpness_quality(f.sharpness, blur, f.exposure)
        trait = traits.get(key)
        quality = photo_quality(
            sharp,
            prominence(sum(p.area for p in here), share),
            favourite=f.favourite,
            picked=f.picked,
            w=weights,
            look=looks.get(key, NEUTRAL),
            smile=_smile_share(trait),
        )
        shots.append(
            Shot(
                key,
                f.taken_local,
                quality,
                weight_of.get(key, 1.0),
                f.favourite,
                frozenset(p.person_key for p in here),
                bool(f.width and f.height and f.width > f.height),
                _faces(here),
                vectors.get(key),
                sharp,
                looks.get(key),
                n.eyes_open_cover and trait is not None and trait.closed_faces > 0,
            )
        )
    return Pool(tuple(shots), people, frame_space)


def named_shares(pool: Pool, chosen: Collection[int]) -> dict[str, float]:
    """The share of the chosen photos each named person is in, by name."""
    shots = [s for s in pool.shots if s.photo_key in chosen]
    if not shots:
        return {}
    shares: dict[str, float] = {}
    for key, person in pool.people.items():
        if person.name is None:
            continue
        n = sum(1 for s in shots if key in s.people)
        if n:
            shares[person.name] = n / len(shots)
    return shares


def member_names(pool: Pool, members: Collection[int], chosen: Collection[int]) -> list[str]:
    """The names of the named ``members`` seen in the chosen photos, the one in most of them first: only people the
    group names are named in its title, whoever else is in the photos."""
    shots = [s for s in pool.shots if s.photo_key in chosen]
    seen = {
        key: sum(1 for s in shots if key in s.people)
        for key in members
        if (person := pool.people.get(key)) is not None and person.name is not None
    }
    ranked = sorted((k for k, n in seen.items() if n), key=lambda k: (-seen[k], k))
    return [str(pool.people[k].name) for k in ranked]
