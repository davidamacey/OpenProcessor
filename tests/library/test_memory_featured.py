"""The featured photos without a database: six a day, none from the last 90 days, earlier years only, a day
is picked once, the strip is checked for eligibility again at every read, and the job is queued at the end
of the memories build. The scenarios with a database (an excluded person, a receipt, a trashed photo) are in
``tests/library/test_memory_featured_db.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.domain.memory_selection import Shot
from src.schemas.curation.library_organise import PhotoTile, sample
from src.services.library.memories import eligibility as elig_module, featured, shots
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shots import Pool


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=7)
DAY = dt.date(2026, 6, 4)
LOCAL_2019 = dt.datetime.combine(dt.date(2019, 1, 1), dt.time.min)
ELIGIBLE = Eligibility(('s.taken_local IS NOT NULL', 'NOT s.hidden'), {'xe_1': 'v'})
VIEW = SimpleNamespace(where=('NOT s.trashed', 'NOT photo_exclusions'), params={'flt_1': 'x'})
"""What ``query.build`` composes for the strip: the view and exclusion clauses of every photo list."""
SOURCE = Path(featured.__file__).parent


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


class World:
    """What the statements of the day answer, and what the job asked and wrote."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.candidates = list(range(100, 140))
        self.recent: set[int] = set()
        self.today: list[int] = []
        self.written: list[tuple[dt.date, list[int]]] = []
        self.asked: dict[str, Any] = {}
        self.pooled: list[int] = []
        self.shown: list[list[int]] = []
        self.monkeypatch = monkeypatch
        self._install()

    def _install(self) -> None:
        patch = self.monkeypatch.setattr

        async def eligibility(*_a: Any) -> Eligibility:
            return ELIGIBLE

        @asynccontextmanager
        async def tx(session: Any, _project: Any) -> AsyncIterator[Any]:
            yield session

        async def profile(*_a: Any) -> Any:
            from src.schemas.curation.memories_profile import MemoriesProfileBody

            return MemoriesProfileBody()

        async def candidate_photos(
            _s: Any, _p: Any, before: Any, where: Any, params: Any, limit: int
        ) -> list[int]:
            self.asked.update(before=before, where=tuple(where), params=params, limit=limit)
            return self.candidates[:limit]

        async def recent_photos(_s: Any, _p: Any, since: dt.date, today: dt.date) -> set[int]:
            self.asked.update(since=since, until=today)
            return set(self.recent)

        async def photos_of_day(*_a: Any) -> list[int]:
            return list(self.today)

        async def add_picks(_s: Any, _p: Any, day: dt.date, keys: list[int]) -> int:
            self.written.append((day, sorted(keys)))
            return len(keys)

        async def shots_of(_s: Any, _p: Any, keys: list[int], *_a: Any) -> Pool:
            self.pooled = list(keys)
            return Pool(tuple(Shot(k, LOCAL_2019, 1.0 - k / 1000) for k in keys), {})

        async def lock(_s: Any, keys: list[int]) -> list[int]:
            return list(keys)

        async def mark_shown(_s: Any, _p: Any, keys: list[int], _now: dt.datetime) -> int:
            self.shown.append(sorted(keys))
            return len(keys)

        patch(featured.photo_exposure, 'mark_shown', mark_shown)
        patch(featured, 'async_session_factory', lambda: _Session)
        patch(featured, 'project_tx', tx)
        patch(featured, 'eligibility', eligibility)
        patch(featured, 'load_profile', profile)
        patch(featured, 'lock_photos', lock)
        patch(featured.reads, 'candidate_photos', candidate_photos)
        patch(featured.reads, 'recent_photos', recent_photos)
        patch(featured.reads, 'photos_of_day', photos_of_day)
        patch(featured.reads, 'add_picks', add_picks)
        patch(shots, 'shots_of', shots_of)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def _build() -> int:
    return asyncio.run(featured.build_day(PROJECT, DAY))


def test_a_day_records_six_photos(world: World) -> None:
    assert _build() == featured.PER_DAY == 6
    ((day, keys),) = world.written
    assert day == DAY
    assert len(keys) == 6
    assert set(keys) <= set(world.candidates)
    assert world.shown == [keys]  # the picks are marked shown (32a5cfac2, lane L-X)


def test_a_photo_shown_in_the_last_90_days_is_never_picked(world: World) -> None:
    world.recent = set(world.candidates[:30])
    _build()
    ((_day, keys),) = world.written
    assert not set(keys) & world.recent
    assert not set(world.pooled) & world.recent
    assert world.asked['since'] == DAY - dt.timedelta(days=90)
    assert world.asked['until'] == DAY


def test_the_candidates_are_the_eligible_photos_of_earlier_years_only(world: World) -> None:
    _build()
    assert world.asked['before'] == dt.datetime.combine(dt.date(2026, 1, 1), dt.time.min)
    assert world.asked['where'] == ELIGIBLE.where
    assert world.asked['params'] == ELIGIBLE.params


def test_the_candidate_read_is_bounded_even_when_many_were_shown_lately(world: World) -> None:
    world.candidates = list(range(100, 100 + featured.CANDIDATES + 600))
    world.recent = set(world.candidates[:500])
    _build()
    assert world.asked['limit'] == featured.CANDIDATES + 500
    assert len(world.pooled) == featured.CANDIDATES


def test_fewer_than_six_photos_left_records_what_there_is(world: World) -> None:
    world.candidates = [100, 101, 102]
    assert _build() == 3


def test_nothing_left_records_nothing(world: World) -> None:
    world.candidates = []
    assert _build() == 0
    assert world.written == []


def test_a_day_that_was_picked_is_not_picked_again(world: World) -> None:
    world.today = [100, 101, 102, 103, 104, 105]
    assert _build() == 0
    assert world.written == []
    assert 'limit' not in world.asked


def test_the_picks_are_diverse_not_just_the_best_by_quality(world: World) -> None:
    similar = [1, 2, 3, 4, 5, 6, 7, 8]
    vectors = {k: ([1.0, 0.0] if k < 7 else [0.0, 1.0]) for k in similar}

    async def shots_of(_s: Any, _p: Any, keys: list[int], *_a: Any) -> Pool:
        import numpy as np

        return Pool(
            tuple(
                Shot(
                    k,
                    LOCAL_2019 + dt.timedelta(days=k * 40),
                    1.0 - k / 100,
                    vector=np.array(vectors[k], dtype=np.float32),
                )
                for k in keys
            ),
            {},
        )

    world.monkeypatch.setattr(shots, 'shots_of', shots_of)
    world.candidates = similar
    _build()
    ((_day, keys),) = world.written
    assert (
        7 in keys or 8 in keys
    )  # the two photos unlike the rest are not dropped for sharper copies


# --- the strip ------------------------------------------------------------------------------


def _tile(key: int) -> PhotoTile:
    return PhotoTile.model_validate(
        sample(PhotoTile) | {'taken_local': f'{2019 + key % 3}-06-14T18:22:05'}
    )


def _serve(monkeypatch: pytest.MonkeyPatch, *, stored: list[int], eligible: set[int]) -> Any:
    seen: dict[str, Any] = {}

    async def eligibility(*_a: Any) -> Eligibility:
        return ELIGIBLE

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield None

    async def photos_of_day(*_a: Any) -> list[int]:
        return stored

    async def among(_s: Any, _p: Any, keys: list[int], where: Any, params: Any) -> set[int]:
        seen.update(keys=list(keys), where=tuple(where), params=params)
        return {k for k in keys if k in eligible}

    async def scope(*_a: Any, **_k: Any) -> None:
        return None

    async def tiles(_s: Any, _scope: Any, keys: list[int]) -> list[tuple[int, PhotoTile]]:
        seen['tiled'] = list(keys)
        return [(k, _tile(k)) for k in keys]

    monkeypatch.setattr(featured, 'eligibility', eligibility)
    monkeypatch.setattr(featured, 'project_tx', tx)
    monkeypatch.setattr(featured.reads, 'photos_of_day', photos_of_day)
    monkeypatch.setattr(featured.eligible_reads, 'eligible_among', among)

    def build(_scope: Any, spec: Any) -> Any:
        seen['listed'] = spec
        return SimpleNamespace(where=VIEW.where, params=VIEW.params)

    monkeypatch.setattr(featured.query, 'library_scope', scope)
    monkeypatch.setattr(featured.query, 'build', build)
    monkeypatch.setattr(featured, 'keyed_tiles_for', tiles)
    return seen


def test_the_strip_applies_the_eligibility_again_at_every_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _serve(monkeypatch, stored=[1, 2, 3, 4, 5, 6], eligible={1, 2, 4, 5, 6})
    got = asyncio.run(featured.get_featured(None, PROJECT, DAY))  # type: ignore[arg-type]
    assert seen['keys'] == [1, 2, 3, 4, 5, 6]
    # the view and exclusion clauses of query.build, then the one eligibility function's conjuncts
    assert seen['where'] == (*VIEW.where, *ELIGIBLE.where)
    assert seen['params'] == {**VIEW.params, **ELIGIBLE.params}
    assert seen['tiled'] == [1, 2, 4, 5, 6]
    assert len(got.photos) == 5


def test_the_strip_says_how_many_years_ago(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, stored=[0, 1, 2], eligible={0, 1, 2})
    got = asyncio.run(featured.get_featured(None, PROJECT, DAY))  # type: ignore[arg-type]
    assert [p.years_ago for p in got.photos] == [DAY.year - 2019, DAY.year - 2020, DAY.year - 2021]


def test_nothing_featured_today_serves_an_empty_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, stored=[], eligible=set())
    assert asyncio.run(featured.get_featured(None, PROJECT, DAY)).photos == []  # type: ignore[arg-type]


# --- the job --------------------------------------------------------------------------------


async def _today(_project: Any) -> dt.date:
    return DAY


def _ctx(*, cancelled: bool = False, slug: str | None = 'holiday') -> Any:
    return SimpleNamespace(project_id=PROJECT, project_slug=slug, cancelled=lambda: cancelled)


def _start(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    started: list[dict[str, Any]] = []

    async def fake(_session: Any, kind: str, project: Any, **fields: Any) -> Any:
        started.append({'kind': kind, 'project': project, **fields})

    monkeypatch.setattr(featured, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(featured, 'start_job', fake)
    monkeypatch.setattr(featured, 'today_of', _today)
    return started


def test_the_job_is_queued_once_a_day_at_the_end_of_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _start(monkeypatch)
    asyncio.run(featured.start_after_build(_ctx(), {'created': 1}))
    assert started == [
        {
            'kind': 'library_featured_build',
            'project': PROJECT,
            'params': {},
            'idempotency_key': 'library_featured:holiday:2026-06-04',
        }
    ]


@pytest.mark.parametrize(
    ('ctx', 'result'),
    [
        (_ctx(cancelled=True), {'created': 1}),
        (_ctx(), {'skipped': 'memories_disabled'}),
        (_ctx(slug=None), {'created': 1}),
    ],
)
def test_a_paused_or_disabled_build_queues_no_featured_job(
    monkeypatch: pytest.MonkeyPatch, ctx: Any, result: dict[str, Any]
) -> None:
    started = _start(monkeypatch)
    asyncio.run(featured.start_after_build(ctx, result))
    assert started == []


def test_a_busy_job_is_not_an_error_and_another_refusal_is(monkeypatch: pytest.MonkeyPatch) -> None:
    _start(monkeypatch)

    async def busy(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(409, {'error': 'job_busy'})

    monkeypatch.setattr(featured, 'start_job', busy)
    assert asyncio.run(featured.start_for_day(PROJECT, 'holiday', DAY)) is False

    async def other(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(422, {'error': 'validation_failed'})

    monkeypatch.setattr(featured, 'start_job', other)
    with pytest.raises(RequestRejectedError):
        asyncio.run(featured.start_for_day(PROJECT, 'holiday', DAY))


def test_the_job_picks_today_in_the_bound_project(
    monkeypatch: pytest.MonkeyPatch, world: World
) -> None:
    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    monkeypatch.setattr(featured, 'bound_job_project', bound)
    monkeypatch.setattr(featured, 'today_of', _today)
    result = asyncio.run(featured.run_featured_job(_ctx()))
    assert result == {'day': '2026-06-04', 'picked': 6}


# --- one eligibility ------------------------------------------------------------------------


def test_no_file_of_this_lane_writes_a_rule_of_its_own() -> None:
    for name in ('featured.py', 'from_prompt.py'):
        path = SOURCE / name
        if path.is_file():
            text = path.read_text(encoding='utf-8')
            for word in ('created_clauses', 'utility_clause', 'vector_index'):
                assert word not in text, f'{name} names {word}: the rule lives in eligibility.py'
    one_place = Path(elig_module.__file__).read_text(encoding='utf-8')
    assert 'created_clauses' in one_place  # the scan looks for a word that the one place holds


def test_the_strip_of_no_given_day_is_the_day_the_library_scope_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, stored=[1], eligible={1})
    asked: list[dt.date] = []

    async def scope(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(today=dt.date(2026, 6, 15))

    async def photos_of_day(_s: Any, _p: Any, day: dt.date) -> list[int]:
        asked.append(day)
        return []

    monkeypatch.setattr(featured.query, 'library_scope', scope)
    monkeypatch.setattr(featured.reads, 'photos_of_day', photos_of_day)
    asyncio.run(featured.get_featured(None, PROJECT))  # type: ignore[arg-type]
    assert asked == [dt.date(2026, 6, 15)]
