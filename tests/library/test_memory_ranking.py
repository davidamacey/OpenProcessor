"""The ranking that learns from saved and dismissed memories.

The first group is offline: the fit on scripted choices, the stored body's bounds, the module's imports and the
absence of generic document routes. The second is the database tier (pending the wave run): the fit and the
switch against stored memories, the weights the daily pick reads, the reset, and that nothing but the one
document is written.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import random
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _curation_app import SCOPED, mount_curation_routers
from _exclusion_worlds import _sql
from _memories_world import bound, meanings_off
from _today_world import TERMS, seed_memory
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.repos import config as config_repo
from src.db.session import async_session_factory, project_tx
from src.domain import memory_ranking as rules
from src.domain.memory_words import ranking_reason
from src.routers.curation import router as curation_router
from src.schemas.curation.library_today import RankingPatch
from src.schemas.curation.memories_profile import MemoriesProfileBody, Surfacing
from src.schemas.curation.memories_ranking import MemoriesRankingBody
from src.services.library import settings as library_settings
from src.services.library.memories import builder, eligibility, ranking, surfacing


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


DEFAULTS = MemoriesProfileBody().weights.model_dump()
T0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
SOURCE = Path(ranking.__file__)


def choices(n: int, seed: int, taste: str) -> list[rules.Decision]:
    """``n`` decisions a day apart: ``people`` saves a memory whose people term is high, ``coin`` flips a coin."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        terms = {name: rnd.uniform(0, 3) for name in rules.FITTED}
        saved = terms['people'] > 1.5 if taste == 'people' else rnd.random() < 0.5
        out.append(rules.Decision(i, 'trip', saved, terms, T0 + dt.timedelta(days=i), i))
    return out


def test_under_fifty_choices_nothing_is_fitted() -> None:
    got = ranking.evaluate(choices(rules.MIN_DECISIONS - 1, 1, 'people'), DEFAULTS)
    assert (got.verdict, got.fitted, got.auc_fitted) == ('not_enough', None, None)


def test_a_taste_that_follows_the_people_term_is_offered_with_a_real_gain() -> None:
    got = ranking.evaluate(choices(120, 1, 'people'), DEFAULTS)
    assert got.verdict == 'offered'
    assert got.auc_fitted is not None
    assert got.auc_default is not None
    assert got.auc_fitted - got.auc_default >= rules.MIN_GAIN
    assert got.fitted is not None
    assert rules.within_bounds(got.fitted, DEFAULTS)
    assert got.fitted['people'] == rules.HIGH * DEFAULTS['people']


def test_a_coin_toss_is_not_offered() -> None:
    got = ranking.evaluate(choices(120, 0, 'coin'), DEFAULTS)
    assert got.verdict == 'no_gain'


def test_the_fit_is_the_same_for_the_same_choices() -> None:
    first = ranking.evaluate(choices(120, 2, 'people'), DEFAULTS)
    again = ranking.evaluate(list(reversed(choices(120, 2, 'people'))), DEFAULTS)
    assert (first.fitted, first.auc_fitted) == (again.fitted, again.auc_fitted)


def test_the_stored_state_after_a_fit_follows_the_rules() -> None:
    offered = ranking.evaluate(choices(120, 1, 'people'), DEFAULTS)
    flat = ranking.evaluate(choices(120, 0, 'coin'), DEFAULTS)
    now = T0 + dt.timedelta(days=200)
    first = ranking.stored_after(MemoriesRankingBody(), offered, DEFAULTS, now)
    assert first.state == 'offered'
    assert first.fitted_weights is not None
    assert first.fitted_weights['recently_shown'] == DEFAULTS['recently_shown']
    assert sum(t.saved + t.dismissed for t in first.kinds.values()) == 120
    on = first.model_copy(update={'state': 'on'})
    assert ranking.stored_after(on, offered, DEFAULTS, now).state == 'on'
    ended = ranking.stored_after(on, flat, DEFAULTS, now)
    assert (ended.state, ended.verdict) == ('no_gain', 'no_gain')


def test_a_stored_body_with_a_weight_outside_its_bounds_fails_to_load() -> None:
    good = ranking.stored_after(
        MemoriesRankingBody(), ranking.evaluate(choices(120, 1, 'people'), DEFAULTS), DEFAULTS, T0
    ).model_dump(mode='json')
    assert MemoriesRankingBody.model_validate(good)
    for name, value in (('people', 2.5), ('size', 0.1)):
        bad = {**good, 'fitted_weights': {**good['fitted_weights'], name: value}}
        with pytest.raises(ValidationError):
            MemoriesRankingBody.model_validate(bad)
    with pytest.raises(ValidationError):
        MemoriesRankingBody.model_validate({'state': 'on'})
    with pytest.raises(ValidationError):
        MemoriesRankingBody.model_validate({**good, 'fitted_weights': None})


@pytest.mark.asyncio
async def test_the_persons_edit_of_the_profile_wins_over_the_fit_they_made_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ranking is on with a fit that scales ``people`` up. The person then edits ``recently_shown`` (never
    learned) and ``size`` (learned): both edits are what the pick and the build use; ``people`` keeps the fit."""
    body = MemoriesRankingBody(
        state='on',
        verdict='offered',
        default_weights=DEFAULTS,
        fitted_weights={**DEFAULTS, 'people': DEFAULTS['people'] * 1.5},
    )

    async def read(*_a: Any, **_k: Any) -> tuple[MemoriesRankingBody, int]:
        return body, 1

    monkeypatch.setattr(ranking, '_read', read)

    async def used(**edited: float) -> dict[str, float]:
        profile = MemoriesProfileBody(weights={**DEFAULTS, **edited})
        return (await ranking.effective_weights(None, uuid.uuid4(), profile)).model_dump()  # type: ignore[arg-type]

    assert (await used())['people'] == DEFAULTS['people'] * 1.5
    after = await used(recently_shown=3.0, size=1.4)
    assert after['recently_shown'] == 3.0
    assert after['size'] == 1.4
    assert after['people'] == DEFAULTS['people'] * 1.5


@pytest.mark.asyncio
async def test_the_fit_is_queued_once_a_day_of_the_libraries_own_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 03:00 UTC on 20 June it is still 19 June in Los Angeles: the day of the key is the 19th."""
    now = dt.datetime(2026, 6, 20, 3, tzinfo=dt.UTC)
    values = library_settings.LibraryValues(time_zone='America/Los_Angeles')
    keys: list[str] = []

    async def moment(*_a: Any, **_k: Any) -> Any:
        return library_settings.moment_of(values, now)

    async def read(*_a: Any, **_k: Any) -> tuple[MemoriesRankingBody, None]:
        return MemoriesRankingBody(), None

    async def count(*_a: Any, **_k: Any) -> int:
        return rules.REFIT_EVERY

    async def start(*_a: Any, idempotency_key: str, **_k: Any) -> None:
        keys.append(idempotency_key)

    @asynccontextmanager
    async def in_tx(*_a: Any, **_k: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(library_settings, 'local_moment', moment)
    monkeypatch.setattr(ranking, '_read', read)
    monkeypatch.setattr(ranking.reads, 'count_decisions', count)
    monkeypatch.setattr(ranking, 'start_job', start)
    monkeypatch.setattr(ranking, 'project_tx', in_tx)
    assert await ranking.start_after_pick(None, uuid.uuid4(), 'holiday')  # type: ignore[arg-type]
    assert keys == [f'{ranking.JOB_KIND}:holiday:2026-06-19']


@pytest.mark.asyncio
async def test_the_walk_of_decided_memories_stops_at_its_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library with more decided memories than the walk allows: it reads ``MAX_WALK`` rows in pages and
    keeps the newest ``MAX_DECISIONS``; it never reads on."""
    asked: list[int] = []
    terms = dict.fromkeys(rules.FITTED, 1.0)

    async def page(
        _s: Any, _p: Any, *, after: tuple[int, int] | None = None, limit: int = ranking.reads.PAGE
    ) -> list[ranking.reads.DecisionRow]:
        first = len(asked) * ranking.reads.PAGE
        asked.append(limit)
        return [
            ranking.reads.DecisionRow(
                first + i,
                10**6 - first - i,
                True,
                'trip',
                terms,
                first + i,
                T0 + dt.timedelta(minutes=first + i),
            )
            for i in range(limit)
        ]

    monkeypatch.setattr(ranking.reads, 'decision_page', page)
    kept = await ranking._newest_decisions(None, uuid.uuid4())  # type: ignore[arg-type]
    assert sum(asked) == ranking.MAX_WALK
    assert len(asked) == ranking.MAX_WALK // ranking.reads.PAGE
    assert len(kept) == rules.MAX_DECISIONS
    assert min(d.claim_id for d in kept) == ranking.MAX_WALK - rules.MAX_DECISIONS


def test_scikit_learn_is_imported_only_inside_the_function_that_fits() -> None:
    tree = ast.parse(SOURCE.read_text())
    top = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    assert not [n for n in top if 'sklearn' in ast.unparse(n)]
    inside = [
        n.name
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and any('sklearn' in ast.unparse(c) for c in ast.walk(n) if isinstance(c, ast.ImportFrom))
    ]
    assert inside == ['_fit']


def test_the_ranking_modules_name_no_exclusion() -> None:
    for module in (SOURCE, Path(rules.__file__)):
        assert 'exclusion' not in module.read_text().lower(), module


@pytest.mark.parametrize('method', ['put', 'post', 'patch', 'delete'])
def test_no_generic_config_route_serves_the_ranking_document(method: str) -> None:
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    client = TestClient(app)
    for path in (
        f'{SCOPED}/memories_rankings/default',
        f'{SCOPED}/memories_rankings',
        f'{SCOPED}/memories_ranking/default',
    ):
        found = client.request(method.upper(), path, json={'state': 'on'})
        assert found.status_code in {404, 405}, (path, found.status_code)


# --- the database tier -----------------------------------------------------------------------

DAY = dt.date(2026, 6, 20)
pg_tier = pytest.mark.usefixtures('_library')


@pytest.fixture
def _library(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    body = MemoriesProfileBody(surfacing=Surfacing(max_overlap=1.0, max_new_per_day=1))

    async def load(*_a: Any, **_k: Any) -> MemoriesProfileBody:
        return body

    monkeypatch.setattr(builder, 'load_profile', load)


def decide(world: dict[str, Any], decisions: list[rules.Decision], batch: int = 0) -> list[int]:
    """Store each decision as a memory of kind ``person`` the person saved or dismissed, with the terms of the
    decision, the claim and the folded state; the keys. All were shown the day before ``DAY``, so the pick
    leaves them alone."""
    keys = []
    for i, d in enumerate(decisions):
        key, _wire = seed_memory(
            world,
            'person',
            dt.date(2019, 6, 1),
            dt.date(2019, 6, 3),
            world['keys'][:1],
            terms={**TERMS, **d.terms},
            state='saved' if d.saved else 'dismissed',
            subject=f'person:{batch}:{i}',
        )
        _sql(
            world['pg'],
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, subject_entity_key, '
            'payload, at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)',
            world['project'],
            'human',
            'api',
            'memory_state_set',
            'entity',
            key,
            json.dumps({'state': 'saved' if d.saved else 'dismissed'}),
            d.decided_at,
        )
        _sql(
            world['pg'],
            'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason) '
            "VALUES (%s, %s, %s, 0, 'new')",
            world['project'],
            DAY - dt.timedelta(days=1),
            key,
        )
        keys.append(key)
    return keys


async def fit(world: dict[str, Any]) -> dict[str, Any]:
    async with bound(world):
        return await ranking.run_fit(world['project'])


async def status(world: dict[str, Any]) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await ranking.status(session, world['project'])


async def switch(world: dict[str, Any], state: str, *, reset: bool = False) -> Any:
    async with bound(world), async_session_factory()() as session:
        return await ranking.patch(
            session, world['project'], RankingPatch(state=state, reset=reset)
        )


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_with_49_choices_the_status_says_not_enough_and_on_is_refused(
    world: dict[str, Any],
) -> None:
    decide(world, choices(rules.MIN_DECISIONS - 1, 1, 'people'))
    assert (await fit(world))['verdict'] == 'not_enough'
    got = await status(world)
    assert (got.state, got.state_label) == ('not_enough', 'Not enough yet')
    assert got.reason == ranking_reason('en', 'not_enough')
    assert got.n_decisions == rules.MIN_DECISIONS - 1
    assert got.weights == got.default_weights
    with pytest.raises(RequestRejectedError) as refused:
        await switch(world, 'on')
    assert refused.value.status_code == 409
    assert got.reason in str(refused.value.detail)


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_a_seeded_taste_is_offered_and_after_on_the_pick_uses_the_fitted_weights(
    world: dict[str, Any],
) -> None:
    decide(world, choices(120, 1, 'people'))
    wide, high = {**TERMS, 'size': 2.0, 'people': 0.0}, {**TERMS, 'size': 0.0, 'people': 1.2}
    seed_memory(
        world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), world['keys'][1:3], terms=wide
    )
    seed_memory(
        world, 'event', dt.date(2020, 2, 1), dt.date(2020, 2, 3), world['keys'][3:5], terms=high
    )
    assert (await fit(world))['verdict'] == 'offered'
    offered = await status(world)
    assert offered.state == 'offered'
    assert offered.auc_fitted is not None
    assert offered.auc_default is not None
    assert offered.auc_fitted - offered.auc_default >= rules.MIN_GAIN
    assert offered.weights == offered.default_weights
    on = await switch(world, 'on')
    assert on.state == 'on'
    assert on.weights == on.fitted_weights
    assert on.weights != on.default_weights
    async with bound(world):
        assert await surfacing.pick_day(world['project'], DAY) == 1
    picked = _sql(
        world['pg'],
        'SELECT d.kind FROM memory_surfaced s JOIN memory_details d USING (entity_key) '
        'WHERE s.project_id = %s AND s.surfaced_on = %s',
        world['project'],
        DAY,
    )
    assert picked == [('event',)]


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_with_the_ranking_off_the_same_pick_follows_the_profile(
    world: dict[str, Any],
) -> None:
    decide(world, choices(120, 1, 'people'))
    seed_memory(
        world, 'trip', dt.date(2020, 1, 1), dt.date(2020, 1, 3), world['keys'][1:3],
        terms={**TERMS, 'size': 2.0, 'people': 0.0},
    )  # fmt: skip
    seed_memory(
        world, 'event', dt.date(2020, 2, 1), dt.date(2020, 2, 3), world['keys'][3:5],
        terms={**TERMS, 'size': 0.0, 'people': 1.2},
    )  # fmt: skip
    await fit(world)
    async with bound(world):
        assert await surfacing.pick_day(world['project'], DAY) == 1
    picked = _sql(
        world['pg'],
        'SELECT d.kind FROM memory_surfaced s JOIN memory_details d USING (entity_key) '
        'WHERE s.project_id = %s AND s.surfaced_on = %s',
        world['project'],
        DAY,
    )
    assert picked == [('trip',)]


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_a_random_taste_is_no_gain_and_on_is_refused_with_the_served_sentence(
    world: dict[str, Any],
) -> None:
    decide(world, choices(120, 0, 'coin'))
    await fit(world)
    got = await status(world)
    assert (got.state, got.state_label) == ('no_gain', 'No gain')
    assert got.reason == ranking_reason('en', 'no_gain')
    with pytest.raises(RequestRejectedError) as refused:
        await switch(world, 'on')
    assert got.reason in str(refused.value.detail)
    assert (await status(world)).state == 'no_gain'


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_reset_gives_back_the_profiles_weights_and_forgets_the_fit(
    world: dict[str, Any],
) -> None:
    decide(world, choices(120, 1, 'people'))
    await fit(world)
    assert (await switch(world, 'on')).weights != DEFAULTS
    off = await switch(world, 'off')
    assert (off.state, off.weights == DEFAULTS) == ('off', True)
    assert off.fitted_weights is not None
    assert (await switch(world, 'on')).state == 'on'
    reset = await switch(world, 'off', reset=True)
    assert (reset.state, reset.weights, reset.fitted_weights) == ('off', DEFAULTS, None)
    with pytest.raises(RequestRejectedError):
        await switch(world, 'on')


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_a_fit_while_on_that_finds_no_gain_turns_it_off_and_says_so(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    decide(world, choices(120, 1, 'people'))
    await fit(world)
    assert (await switch(world, 'on')).state == 'on'
    flat = choices(120, 0, 'coin')

    async def newest(*_a: Any) -> list[rules.Decision]:
        return flat

    monkeypatch.setattr(ranking, '_newest_decisions', newest)
    assert (await fit(world))['state'] == 'no_gain'
    got = await status(world)
    assert got.state == 'no_gain'
    assert got.reason == ranking_reason('en', 'no_gain')
    assert got.weights == DEFAULTS


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_the_fit_and_the_switch_write_one_document_and_nothing_else(
    world: dict[str, Any],
) -> None:
    decide(world, choices(120, 1, 'people'))
    tables = (
        'exclusion_rules',
        'photo_exclusions',
        'entity_state',
        'memory_details',
        'memory_surfaced',
    )

    def snapshot() -> dict[str, list[Any]]:
        with psycopg.connect(world['pg'].conninfo('super'), autocommit=True) as conn:
            return {
                t: conn.execute(
                    f'SELECT * FROM {t} WHERE project_id = %s ORDER BY 1, 2', (world['project'],)
                ).fetchall()
                for t in tables
            }

    def documents() -> list[Any]:
        return _sql(
            world['pg'],
            'SELECT kind, name FROM config_documents WHERE project_id = %s ORDER BY 1, 2',
            world['project'],
        )

    before, before_docs = snapshot(), documents()
    await fit(world)
    await switch(world, 'on')
    await switch(world, 'off', reset=True)
    assert snapshot() == before
    assert documents() == [*before_docs, ('memories_ranking', 'default')]


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_the_eligibility_clauses_are_the_same_with_the_ranking_on_and_off(
    world: dict[str, Any],
) -> None:
    decide(world, choices(120, 1, 'people'))
    await fit(world)

    async def clauses() -> Any:
        async with async_session_factory()() as session:
            e = await eligibility.eligibility(session, world['project'])
        return e.where, e.params, e.weight_sql

    off = await clauses()
    await switch(world, 'on')
    assert await clauses() == off
    await switch(world, 'off')
    assert await clauses() == off


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_a_stored_document_past_its_bounds_is_never_used(world: dict[str, Any]) -> None:
    """Written around the service (a config write that skips the body model): the weights of the profile are
    used, and the status still loads."""
    bad = {
        'state': 'on',
        'verdict': 'offered',
        'default_weights': DEFAULTS,
        'fitted_weights': {**DEFAULTS, 'people': 9.0},
    }
    async with async_session_factory()() as session, project_tx(session, world['project']):
        await config_repo.save_config(
            session,
            project_id=world['project'],
            kind=ranking.KIND,
            name=ranking.DOCUMENT,
            body=bad,
            expected_revision=None,
        )
    async with async_session_factory()() as session, project_tx(session, world['project']):
        profile = await builder.load_profile(session, world['project'])
        used = await ranking.effective_weights(session, world['project'], profile)
    assert used.model_dump() == DEFAULTS
    assert (await status(world)).state == 'off'


@pg_tier
@pytest.mark.db
@pytest.mark.asyncio
async def test_a_fit_starts_after_the_pick_only_when_ten_more_choices_were_made(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[int] = []

    async def start(*_a: Any, **_k: Any) -> None:
        started.append(1)

    monkeypatch.setattr(ranking, 'start_job', start)
    decide(world, choices(60, 1, 'people'))

    async def after() -> bool:
        async with bound(world), async_session_factory()() as session:
            return await ranking.start_after_pick(session, world['project'], 'ranking-test')

    assert await after()
    await fit(world)
    assert not await after()
    decide(world, choices(rules.REFIT_EVERY, 5, 'people'), batch=1)
    assert await after()
    assert len(started) == 2
