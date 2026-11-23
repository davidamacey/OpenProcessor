"""Send a library selection to a labelling project: the dry run's counts, the refusals, and (with the
job) the copy through the combine's one page step (database tests, pending the wave run).

The source is a ``RecordWorld`` project seeded through the production ingest and label paths, so the
photos, objects and class names are real rows; the world's projects are workspace rows, which the
service does not check on the source side (the route's ``require_library`` guard does).
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_people import (
    ExistingProjectTarget,
    NewProject,
    NewProjectTarget,
    SendToProjectRequest,
)
from src.services.library import send_to_project as send
from tests.projects.combine.world import RecordWorld


if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.db

CAR = {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'car'}
TRUCK = {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'truck'}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_registry: Any) -> RecordWorld:
    return RecordWorld(tmp_path, monkeypatch, pg_registry)


def _id(world: RecordWorld, slug: str) -> uuid.UUID:
    project = world.records[slug].id
    assert project is not None
    return project


def _request(world: RecordWorld, target: Any, **more: Any) -> SendToProjectRequest:
    return SendToProjectRequest(
        selection=LibrarySelection(image_ids=list(world.images('lib'))),
        target=target,
        dry_run=True,
        **more,
    )


async def _library(world: RecordWorld) -> None:
    await world.project('lib', ['car', 'truck'])
    await world.add_image('lib', seed=1, items=[CAR, TRUCK])
    await world.add_image('lib', seed=2, items=[CAR])
    await world.add_image('lib', seed=3, items=[TRUCK])


@pytest.mark.asyncio
async def test_a_dry_run_counts_the_photos_the_target_lacks_and_the_classes_by_name(
    world: RecordWorld,
) -> None:
    await _library(world)
    await world.project('cars', ['truck', 'car'])  # the same names, other numbers
    await world.add_image('cars', seed=3, items=[])  # already holds photo 3 by content
    before = world.snapshot('lib')

    answer = await send.send_to_project(
        _id(world, 'lib'), _request(world, ExistingProjectTarget(slug='cars'))
    )

    assert (answer.dry_run, answer.job_id, answer.n_left_out_by_rules) == (True, None, 0)
    assert answer.n_photos == 2
    assert answer.n_items == 3
    assert [(c.class_name, c.count) for c in answer.classes] == [('car', 2), ('truck', 1)]
    assert world.snapshot('lib') == before


@pytest.mark.asyncio
async def test_a_dry_run_without_items_counts_photos_only(world: RecordWorld) -> None:
    await _library(world)
    await world.project('cars', ['car'])

    answer = await send.send_to_project(
        _id(world, 'lib'),
        _request(world, ExistingProjectTarget(slug='cars'), include_items=False),
    )

    assert (answer.n_photos, answer.n_items, answer.classes) == (3, 0, [])


@pytest.mark.asyncio
async def test_a_new_target_holds_nothing_so_every_photo_counts(world: RecordWorld) -> None:
    await _library(world)
    target = NewProjectTarget(new=NewProject(slug='fresh', display_name='Fresh'))

    answer = await send.send_to_project(_id(world, 'lib'), _request(world, target))

    assert (answer.n_photos, answer.n_items) == (3, 4)


@pytest.mark.asyncio
async def test_a_target_that_is_a_library_is_refused(world: RecordWorld) -> None:
    await _library(world)
    other = await world.project('memories', [])
    world.records['memories'] = dataclasses.replace(other, kind='library')

    with pytest.raises(RequestRejectedError) as refused:
        await send.send_to_project(
            _id(world, 'lib'), _request(world, ExistingProjectTarget(slug='memories'))
        )

    assert refused.value.detail['error'] == 'validation_failed'
    assert refused.value.detail['reason'] == 'target_is_library'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'code'),
    [
        ('building', 'project_building'),
        ('deleting', 'project_deleting'),
        ('archived', 'project_archived'),
        ('failed', 'project_failed'),
    ],
)
async def test_a_target_that_is_not_active_is_refused(
    world: RecordWorld, status: str, code: str
) -> None:
    await _library(world)
    await world.project('busy', [], status=status)

    with pytest.raises(RequestRejectedError) as refused:
        await send.send_to_project(
            _id(world, 'lib'), _request(world, ExistingProjectTarget(slug='busy'))
        )

    assert (refused.value.status_code, refused.value.detail['error']) == (409, code)


@pytest.mark.asyncio
async def test_an_unknown_target_and_a_taken_new_slug_are_refused(
    world: RecordWorld,
) -> None:
    await _library(world)
    library = _id(world, 'lib')

    with pytest.raises(RequestRejectedError) as unknown:
        await send.send_to_project(library, _request(world, ExistingProjectTarget(slug='nope')))
    taken = NewProjectTarget(new=NewProject(slug='lib', display_name='Again'))
    with pytest.raises(RequestRejectedError) as clash:
        await send.send_to_project(library, _request(world, taken))

    assert unknown.value.detail['error'] == 'project_not_found'
    assert clash.value.detail['error'] == 'slug_taken'


@pytest.mark.asyncio
async def test_a_selection_over_the_bound_is_refused_and_a_photo_without_content_hash_too(
    world: RecordWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _library(world)
    await world.project('cars', [])
    library = _id(world, 'lib')
    request = _request(world, ExistingProjectTarget(slug='cars'))

    monkeypatch.setattr(send, 'MAX_SEND_PHOTOS', 2)
    with pytest.raises(RequestRejectedError) as large:
        await send.send_to_project(library, request)
    monkeypatch.setattr(send, 'MAX_SEND_PHOTOS', 50_000)
    from fixtures.job_rows import sql

    sql(world.pg, 'UPDATE photos SET content_sha256 = NULL WHERE project_id = %s', library)
    with pytest.raises(RequestRejectedError) as unhashed:
        await send.send_to_project(library, request)

    assert (large.value.detail['reason'], large.value.detail['limit']) == ('send_too_large', 2)
    assert unhashed.value.detail['reason'] == 'photo_unhashed'
