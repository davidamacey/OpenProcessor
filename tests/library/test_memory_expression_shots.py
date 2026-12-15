"""What the memories' shots read of faces' expressions (plan 17 CQ9): the counts feed the smile term and the
closed-eyes flag only while the library serves expressions; with faces off or covered they are not even read."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import library_memory_reads as reads
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import culling_profile, expressions_access
from src.services.library.memories import shots
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.services.library.memories.eligibility import Eligibility


PROJECT = uuid.UUID(int=3)
TAKEN = dt.datetime(2024, 5, 1, 12, 0, tzinfo=dt.UTC)


class _Session:
    pass


class _Eligibility:
    weight_sql = '1.0'
    params: dict[str, Any] = {}
    where: tuple[str, ...] = ()


async def _run(
    monkeypatch: pytest.MonkeyPatch, *, served: bool, profile: MemoriesProfileBody
) -> tuple[shots.Pool, list[str]]:
    read: list[str] = []

    async def blur(session: Any, project: uuid.UUID) -> float:
        return 60.0

    async def facts(session: Any, project: uuid.UUID, keys: Any) -> list[reads.PhotoFacts]:
        return [reads.PhotoFacts(k, TAKEN, False, False, 120.0, 0.0, 400, 300) for k in keys]

    async def weights(*args: Any) -> dict[int, float]:
        return {}

    async def nobody(*args: Any) -> list[Any]:
        return []

    async def traits(session: Any, project: uuid.UUID, keys: Any) -> list[reads.FaceTraits]:
        read.append('traits')
        return [reads.FaceTraits(1, 2, 1, 2), reads.FaceTraits(2, 2, 0, 0)]

    async def access(session: Any, project: uuid.UUID) -> bool:
        return served

    async def no_vectors(*args: Any) -> tuple[None, dict[int, Any]]:
        return None, {}

    monkeypatch.setattr(culling_profile, 'blur_limit', blur)
    monkeypatch.setattr(reads, 'photo_facts', facts)
    monkeypatch.setattr(reads, 'photo_weights', weights)
    monkeypatch.setattr(reads, 'people_of_photos', nobody)
    monkeypatch.setattr(reads, 'face_traits', traits)
    monkeypatch.setattr(expressions_access, 'served', access)
    monkeypatch.setattr(shots, '_vectors', no_vectors)
    pool = await shots.shots_of(
        fake_session(_Session()), PROJECT, [1, 2], cast('Eligibility', _Eligibility()), profile
    )
    return pool, read


def _profile(smile: float) -> MemoriesProfileBody:
    body = MemoriesProfileBody()
    return body.model_copy(
        update={'selection': body.selection.model_copy(update={'quality_smile': smile})}
    )


@pytest.mark.anyio
async def test_with_expressions_served_a_closed_eyed_photo_is_flagged_and_a_smile_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, read = await _run(monkeypatch, served=True, profile=_profile(0.5))
    blinked, calm = pool.shots
    assert read == ['traits']
    assert blinked.eyes_closed
    assert not calm.eyes_closed
    assert blinked.quality > calm.quality


@pytest.mark.anyio
async def test_the_smile_weight_defaults_to_zero_so_scores_do_not_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on, _ = await _run(monkeypatch, served=True, profile=_profile(0.0))
    off, _ = await _run(monkeypatch, served=False, profile=_profile(0.0))
    assert [s.quality for s in on.shots] == [s.quality for s in off.shots]
    assert MemoriesProfileBody().selection.quality_smile == 0.0
    assert MemoriesProfileBody().selection.eyes_open_cover is True


@pytest.mark.anyio
async def test_faces_off_with_traits_stored_reads_nothing_and_flags_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, read = await _run(monkeypatch, served=False, profile=_profile(0.5))
    assert read == []
    assert not any(s.eyes_closed for s in pool.shots)
    baseline, _ = await _run(monkeypatch, served=False, profile=_profile(0.0))
    # no smile share is added from stored counts: the photos score no higher than with the weight at 0
    assert all(a.quality <= b.quality for a, b in zip(pool.shots, baseline.shots, strict=True))


@pytest.mark.anyio
async def test_the_cover_switch_off_never_flags_closed_eyes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = MemoriesProfileBody()
    off = body.model_copy(
        update={'selection': body.selection.model_copy(update={'eyes_open_cover': False})}
    )
    pool, _ = await _run(monkeypatch, served=True, profile=off)
    assert not any(s.eyes_closed for s in pool.shots)
