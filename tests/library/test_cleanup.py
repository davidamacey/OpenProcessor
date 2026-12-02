"""The clean-up page: its categories, their bytes and sentences, and the files on the folders that repeat
a stored photo.

Offline: the served filters, the near-copy rule field's test, what quarantine changes in a category's
bytes and sentence, a duplicate file's path under its folder. Database tests (``db`` mark, pending the
wave run): a category's count equals its list and its bytes the sum over that list, an ``edited_copy``
stack is not in the near-copy category, a photo flagged as utility by its metadata is counted, and the
files that repeat a photo are found across two sources.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _exclusion_worlds import _sql
from _stack_worlds import GROUP_A, GROUP_B, seed_run

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import stacks as stacks_filter
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import library_cleanup as repo
from src.db.session import async_session_factory, project_tx
from src.domain.cleanup import MERGED_REASON
from src.services.library import cleanup, query, timeline


if TYPE_CHECKING:
    from src.schemas.curation.library_tidy import CleanupKind


# --- offline -------------------------------------------------------------------------------


def test_every_photo_category_opens_an_uncollapsed_list_of_its_own_filter() -> None:
    near = cleanup.CATEGORY_FILTERS['near_copies']
    assert json.loads(near.rule or '{}')['rules'] == [
        {'field': 'cleanup', 'op': 'is', 'value': True}
    ]
    assert json.loads(cleanup.CATEGORY_FILTERS['utility'].rule or '{}')['rules'][0]['field'] == (
        'utility'
    )
    assert cleanup.CATEGORY_FILTERS['blurry'].quality == 'low'
    assert all(f.collapse_stacks is False for f in cleanup.CATEGORY_FILTERS.values())


def _scope(run: uuid.UUID | None) -> Any:
    scope = LibraryScope.__new__(LibraryScope)
    object.__setattr__(scope, 'stack_run_id', run)
    return scope


def test_the_near_copy_rule_matches_nothing_without_a_run() -> None:
    assert stacks_filter.condition('cleanup', 'is', True, _scope(None), Binder()) == '(FALSE)'


def test_the_near_copy_rule_holds_near_copy_stacks_only_and_never_the_top() -> None:
    b = Binder()
    test = stacks_filter.condition('cleanup', 'is', True, _scope(uuid.uuid4()), b)
    assert 'g.reason = ' in test
    assert MERGED_REASON in b.params.values()
    assert 's.photo_key <> pick.top_key' in test
    assert 's.photo_key <> g.auto_top_key' in test
    assert stacks_filter.condition(
        'cleanup', 'is', False, _scope(uuid.uuid4()), Binder()
    ).startswith('NOT ')
    with pytest.raises(ValueError, match='true or false'):
        stacks_filter.condition('cleanup', 'is', 'yes', _scope(None), Binder())


_TOTALS = repo.Totals(n=3, bytes=7_000_000, uploaded=2_000_000, folders=5_000_000)


def test_with_quarantine_on_folder_originals_are_moved_not_freed() -> None:
    on = cleanup._category('blurry', _TOTALS, quarantine=True, filter_=None)
    assert (on.bytes, on.bytes_freed, on.bytes_moved) == (7_000_000, 2_000_000, 5_000_000)
    assert 'frees 2.0 MB' in on.sentence
    assert '5.0 MB of originals on your folders only move' in on.sentence


def test_with_quarantine_off_folder_originals_are_neither_freed_nor_moved() -> None:
    off = cleanup._category('blurry', _TOTALS, quarantine=False, filter_=None)
    assert (off.bytes_freed, off.bytes_moved) == (2_000_000, 0)
    assert 'stay where they are' in off.sentence


def test_an_uploaded_original_is_freed_whole() -> None:
    uploaded = repo.Totals(n=1, bytes=4_000, uploaded=4_000, folders=0)
    one = cleanup._category('blurry', uploaded, quarantine=True, filter_=None)
    assert (one.bytes_freed, one.bytes_moved) == (4_000, 0)
    assert one.sentence == 'Emptying the trash frees 4.0 kB.'


def test_a_category_over_its_budget_is_served_unknown() -> None:
    unknown = repo.Totals(0, 0, 0, 0, unknown=True)
    served = cleanup._category('utility', unknown, quarantine=False, filter_=None)
    assert served.count_unknown is True


def test_a_duplicate_files_path_is_relative_to_its_source_folder() -> None:
    row = repo.DuplicateRow(
        uuid.uuid4(), 'ab' * 16, '/nas/Trips/IMG_1 (copy).JPG\x1fv2', 'NAS', '/nas', uuid.uuid4(), 1
    )
    assert cleanup._relative(row) == 'Trips/IMG_1 (copy).JPG'
    outside = repo.DuplicateRow(uuid.uuid4(), 'ab' * 16, '/x/y.jpg', 'NAS', '/nas', uuid.uuid4(), 1)
    assert cleanup._relative(outside) == '/x/y.jpg'


# --- database tests (pending the wave run) --------------------------------------------------


def _sizes(world: dict[str, Any], keys: dict[int, tuple[str, int]]) -> None:
    for key, (storage, size) in keys.items():
        _sql(
            world['pg'],
            'UPDATE photos SET storage_key = %s, size_bytes = %s WHERE photo_key = %s',
            storage, size, key,
        )  # fmt: skip


async def _listed(world: dict[str, Any], kind: CleanupKind) -> list[int]:
    spec = query.spec_of(cleanup.CATEGORY_FILTERS[kind])
    async with async_session_factory()() as session, project_tx(session, world['project']):
        scope = await timeline.scope_for(session, world['project'], spec)
        page = await query.page_keys(
            session, scope, query.ListSpec(timeline.defaulted(scope, spec)), cursor=None, limit=500
        )
    return page.photo_keys


async def _categories(world: dict[str, Any]) -> dict[str, Any]:
    async with async_session_factory()() as session:
        served = await cleanup.get_cleanup(session, world['project'])
    return {c.kind: c for c in served.categories}


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_near_copy_count_equals_its_list_and_leaves_an_edited_copy_stack_out(
    world: dict[str, Any],
) -> None:
    keys = world['keys']
    lineage_a, lineage_b = seed_run(world, [GROUP_A, GROUP_B])
    for lineage, top in ((lineage_a, keys[1]), (lineage_b, keys[4])):
        _sql(
            world['pg'],
            'UPDATE near_dup_groups SET auto_top_key = %s WHERE lineage_id = %s',
            top,
            lineage,
        )
    _sql(
        world['pg'],
        "UPDATE near_dup_groups SET reason = 'edited_copy' WHERE lineage_id = %s",
        lineage_b,
    )
    _sizes(
        world,
        {
            keys[0]: ('store/projects/1/originals/aa/x', 1_000),
            keys[2]: ('source/source_root/a.jpg', 3_000),
        },
    )
    listed = await _listed(world, 'near_copies')
    assert sorted(listed) == sorted([keys[0], keys[2]])
    near = (await _categories(world))['near_copies']
    assert (near.count, near.bytes, near.bytes_freed) == (2, 4_000, 1_000)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_flagged_as_utility_by_its_metadata_is_in_the_utility_category(
    world: dict[str, Any],
) -> None:
    flagged = world['keys'][5]
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        flagged,
    )
    assert await _listed(world, 'utility') == [flagged]
    assert (await _categories(world))['utility'].count == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_files_that_repeat_a_stored_photo_are_found_across_two_sources(
    world: dict[str, Any],
) -> None:
    roots = cleanup._roots()
    root = roots['source_root'].rstrip('/')
    keys, ids = world['keys'], world['ids']
    _sizes(world, {keys[0]: ('source/source_root/trips/a.jpg', 2_000)})
    sources = []
    for name in ('NAS', 'Phone dump'):
        ((source,),) = _sql(
            world['pg'],
            "INSERT INTO ingest_sources (project_id, name, kind, config, schedule) VALUES (%s, %s, 'folder', "
            '%s::jsonb, %s::jsonb) RETURNING id',
            world['project'], name, json.dumps({'path': root}), '{}',
        )  # fmt: skip
        sources.append(source)
    rows = [
        (sources[0], f'{root}/trips/a.jpg\x1fv1'),
        (sources[0], f'{root}/trips/a copy.jpg\x1fv1'),
        (sources[1], f'{root}/dump/a.jpg\x1fv1'),
    ]
    for source, file_key in rows:
        _sql(
            world['pg'],
            "INSERT INTO ingest_source_files (source_id, file_key, status, image_id) VALUES (%s, %s, 'done', %s)",
            source, file_key, ids[keys[0]],
        )  # fmt: skip
    async with async_session_factory()() as session:
        first = await cleanup.duplicate_files(session, world['project'], cursor=None, limit=1)
        assert first.total == 2
        assert first.next_cursor is not None
        second = await cleanup.duplicate_files(
            session, world['project'], cursor=first.next_cursor, limit=1
        )
    paths = {(f.source_name, f.path) for f in (*first.files, *second.files)}
    assert paths == {('NAS', 'trips/a copy.jpg'), ('Phone dump', 'dump/a.jpg')}
    assert {f.size_bytes for f in (*first.files, *second.files)} == {2_000}
    assert second.next_cursor is None
