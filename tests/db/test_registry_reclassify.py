"""The registry-growth reclassification on a real record (slice S8d).

Two items carry an unmatched VLM answer whose text is now a registry class. The pass rewrites the
opinion of the one nobody decided and leaves a person's item alone; the lock is proven by the
mutation noted on the second test. Pending the wave run (PostgreSQL 18 with the 0017e schema).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
import test_ingest_record as ingest
import test_rerun_restores_state as restores
from _class_registry_fake import class_entry

from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.services.classes.registry import RegistryDoc
from src.services.curation.ingest_index import commit_group
from src.services.curation.registry_reclassify import reclassify_unmatched
from src.services.curation.vlm_rows import opinion_row
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK
from src.services.record.apply import apply
from src.services.record.context import fold_context


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

world = ingest.world
RAW = 'Car'


def _registry() -> Any:
    return RegistryDoc(classes=[class_entry(0, 'car')])


def _unmatched(project: uuid.UUID, keys: list[int]) -> None:
    async def write() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            analyser = await get_or_create_analyser(
                session, kind='vlm', name='m', version='1', params={}
            )
            rows = [
                {
                    'item_key': k,
                    'analyser_id': analyser,
                    **opinion_row(outcome='unmatched', raw_label=RAW, confidence_cat='high'),
                }
                for k in keys
            ]
            await apply(
                session,
                project,
                results=[ResultWrite('class_opinions', rows)],
                item_keys=keys,
                context=await fold_context(session, project),
            )

    asyncio.run(write())


def _opinions(pg_env: Any, project: uuid.UUID) -> dict[int, tuple[str, str | None]]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT item_key, outcome, class_name FROM class_opinions WHERE project_id = %s '
            "AND source = 'vlm'",
            (project,),
        ).fetchall()
    return {r[0]: (r[1], r[2]) for r in rows}


@pytest.fixture
def two_unmatched(world: Any, pg_env: Any) -> Any:
    photo = ingest._prepared('reclassify', world.dims)
    [first] = asyncio.run(commit_group(ingest._service(), [photo]))
    assert first.result.status == 'success', first.result
    restores._registry(pg_env, world.record.id)
    state = restores._state(pg_env, world.record.id)
    keys = [state[c]['key'] for c in first.crop_ids]
    _unmatched(world.record.id, keys)
    return first.crop_ids, keys


def test_a_dry_run_counts_the_matches_and_writes_nothing(
    world: Any, pg_env: Any, two_unmatched: Any
) -> None:
    _crops, keys = two_unmatched

    result = asyncio.run(reclassify_unmatched(registry=_registry(), pack=GENERIC_ITEM_PACK))

    assert (result.matched, result.converted, result.by_class['car']) == (2, 0, 2)
    assert {o for o, _ in _opinions(pg_env, world.record.id).values()} == {'unmatched'}
    assert len(keys) == 2


def test_the_pass_rewrites_an_undecided_item_and_never_a_persons(
    world: Any, pg_env: Any, two_unmatched: Any
) -> None:
    """The labelled item is validated: with ``NOT s.class_validated`` removed from
    ``reclassify_reads._ELIGIBLE`` its opinion is rewritten as well and the first assertion fails."""
    (kept, free), (kept_key, free_key) = two_unmatched
    restores._label(kept)

    result = asyncio.run(
        reclassify_unmatched(registry=_registry(), pack=GENERIC_ITEM_PACK, dry_run=False)
    )

    assert result.converted == 1
    opinions = _opinions(pg_env, world.record.id)
    assert opinions[kept_key] == ('unmatched', None)
    assert opinions[free_key] == ('reclassified', 'car')
    state = restores._state(pg_env, world.record.id)
    assert (state[kept]['source'], state[kept]['class_id']) == ('human', 0)
    assert (state[free]['source'], state[free]['class_id']) == ('vlm_reclassified', 0)


def test_a_holdout_item_is_never_rewritten(world: Any, pg_env: Any, two_unmatched: Any) -> None:
    """The lock rule: with ``NOT {CLASS_LOCKED}`` removed from ``reclassify_reads._ELIGIBLE`` the
    holdout item's opinion is rewritten and this fails."""
    _crops, (held_key, free_key) = two_unmatched
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE item_state SET holdout = true WHERE item_key = %s', (held_key,))

    result = asyncio.run(
        reclassify_unmatched(registry=_registry(), pack=GENERIC_ITEM_PACK, dry_run=False)
    )

    assert result.converted == 1
    opinions = _opinions(pg_env, world.record.id)
    assert opinions[held_key] == ('unmatched', None)
    assert opinions[free_key] == ('reclassified', 'car')


def test_a_second_pass_finds_nothing(world: Any, pg_env: Any, two_unmatched: Any) -> None:
    asyncio.run(reclassify_unmatched(registry=_registry(), pack=GENERIC_ITEM_PACK, dry_run=False))

    again = asyncio.run(
        reclassify_unmatched(registry=_registry(), pack=GENERIC_ITEM_PACK, dry_run=False)
    )

    assert (again.labels, again.converted) == (0, 0)
