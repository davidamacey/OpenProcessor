"""Import undo removes its photos (lane ER-a step 9, which reverses 22b96e153 as ruled).

The request takes ``remove_images`` (default true) and the report counts ``images_deleted`` beside
``images_kept``. An undo with ``remove_images`` erases, through the erasure runner, exactly the photos
the import created that no other import, no combine and no live human claim holds; a dry run counts
them and erases nothing.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest
from fastapi import Response

from curation.dataset_import import harness
from curation.dataset_import.harness import Harness, map_all, write_image, write_yolo
from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.routers.curation import datasets
from src.routers.curation._dataset_import_models import DatasetUndoReportWire, DatasetUndoRequest
from src.services.classes.registry import ClassRegistry
from src.services.curation.dataset_import.undo import UndoReport, undo_record
from src.services.erasure import files
from src.services.rejections import rejection
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path


def test_the_request_removes_images_unless_told_not_to() -> None:
    assert DatasetUndoRequest.model_validate({}).remove_images is True
    assert DatasetUndoRequest.model_validate({'remove_images': False}).remove_images is False


def test_the_report_counts_images_deleted_on_both_sides() -> None:
    report = UndoReport(import_id='imp', dry_run=True).to_dict()
    assert (report['images_deleted'], report['images_kept']) == (0, 0)
    assert {'images_deleted', 'images_kept'} <= set(DatasetUndoReportWire.model_fields)


@pytest.mark.asyncio
async def test_a_real_undo_that_removes_images_needs_its_job() -> None:
    with pytest.raises(ValueError, match='job id'):
        await undo_record(str(uuid.uuid4()), remove_images=True)


@pytest.mark.asyncio
async def test_the_route_answers_409_protected_by_model_before_it_starts_a_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[object] = []

    async def open_import(_import_id: str) -> object:
        return object()

    async def start_undo(view: object, **_kw: object) -> object:
        started.append(view)
        return view

    async def refuse(import_id: str) -> None:
        raise rejection(409, 'protected_by_model', 'a model saw these', import_id=import_id)

    monkeypatch.setattr(datasets, '_open', open_import)
    monkeypatch.setattr(datasets.control, 'check_undoable', lambda _view: None)
    monkeypatch.setattr(datasets.control, 'start_undo', start_undo)
    monkeypatch.setattr(datasets, 'refuse_protected_undo', refuse)
    with pytest.raises(RequestRejectedError) as raised:
        await datasets.undo_dataset_import(
            'imp',
            DatasetUndoRequest(dry_run=False),
            Response(),
            registry=fake_as(ClassRegistry, None),
        )
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'protected_by_model'
    assert started == []


# --- database ----------------------------------------------------------------------------------


def _rows(query: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(harness.PG.conninfo('super'), autocommit=True) as conn:
        return conn.execute(query, params).fetchall()


def _photos_by_stem(import_id: str) -> dict[str, int]:
    return dict(
        _rows('SELECT source_stem, photo_key FROM photo_provenance WHERE import_id = %s', import_id)
    )


def _hold(project: uuid.UUID, held_by_import: int, held_by_combine: int) -> None:
    """A second import names one photo, a combine names another."""
    other = _rows(
        'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
        "VALUES (%s, 'other', 'yolo', '[]', '{}') RETURNING id",
        project,
    )[0][0]
    _rows(
        'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id) VALUES '
        "(%s, %s, 'import', %s), (%s, %s, 'combine', NULL) RETURNING provenance_key",
        held_by_import,
        project,
        other,
        held_by_combine,
        project,
    )


def _undo_job(project: uuid.UUID) -> uuid.UUID:
    job = uuid.uuid4()
    _rows(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'dataset_import_undo', 'jobs', 'queued', interval '1 hour', 'test') "
        'RETURNING id',
        job,
        project,
    )
    return job


@pytest.mark.db
@pytest.mark.asyncio
async def test_undo_erases_exactly_the_photos_only_the_import_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(
        root,
        names=['car'],
        images={'a': ['0 0.3 0.3 0.2 0.2'], 'b': [], 'c': [], 'd': [], 'e': []},
    )
    write_image(root / 'images/train/e.jpg', color='black')  # write_yolo has four colours
    (root / 'labels/train/e.txt').write_text('')
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    front = MagicMock()
    front.forget_derived = AsyncMock(return_value=1)
    front.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: front)
    project = current_project_id()
    photos = _photos_by_stem(store.import_id)
    assert set(photos) == {'a', 'b', 'c', 'd', 'e'}
    h.registry.add('bus')
    await h.person_label(list(h.items), 'bus')  # a person holds photo a
    _hold(project, photos['b'], photos['c'])
    _rows('UPDATE dataset_import_images SET detail = detail || \'{"image_created": false}\' '
          'WHERE import_id = %s AND photo_key = %s RETURNING 1', store.import_id, photos['d'])  # fmt: skip

    dry = await h.undo(store.import_id, dry_run=True, remove_images=True, created_classes={})
    assert (dry.images_deleted, dry.images_kept) == (1, 4)
    assert len(_rows('SELECT 1 FROM photos WHERE project_id = %s', project)) == 5

    report = await h.undo(
        store.import_id, remove_images=True, job_id=_undo_job(project), created_classes={}
    )
    assert (report.images_deleted, report.images_kept) == (1, 4)
    left = {k for (k,) in _rows('SELECT photo_key FROM photos WHERE project_id = %s', project)}
    assert left == {photos['a'], photos['b'], photos['c'], photos['d']}
    purges = _rows(
        "SELECT counts->>'photos' FROM privacy_purges WHERE kind = 'photos' ORDER BY at DESC LIMIT 1"
    )
    assert purges == [('1',)]


@pytest.mark.db
@pytest.mark.asyncio
async def test_undo_without_remove_images_keeps_every_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': ['0 0.3 0.3 0.2 0.2'], 'b': []})
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    report = await h.undo(store.import_id, created_classes={})
    assert (report.images_deleted, report.images_kept) == (0, 2)
    assert len(_rows('SELECT 1 FROM photos WHERE project_id = %s', current_project_id())) == 2


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_a_person_labels_between_the_page_and_its_erase_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation.dataset_import import undo

    h = Harness(tmp_path, monkeypatch)
    h.registry.add('car')
    root = tmp_path / 'ds'
    write_yolo(root, names=['car'], images={'a': ['0 0.3 0.3 0.2 0.2'], 'b': []})
    store, _ = await h.run(h.request(root, map_all(h.registry, 'car')))
    front = MagicMock()
    front.forget_derived = AsyncMock(return_value=1)
    front.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: front)
    project = current_project_id()
    photos = _photos_by_stem(store.import_id)
    erase = undo.erase_photos

    async def label_then_erase(*args: Any, **kwargs: Any) -> Any:
        # the page has committed; a person's act (the photo lock, then the claim) commits first
        with psycopg.connect(harness.PG.conninfo('super')) as conn:
            conn.execute(
                'SELECT 1 FROM photos WHERE photo_key = %s FOR NO KEY UPDATE', (photos['b'],)
            )
            conn.execute(
                'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
                """payload) VALUES (%s, 'human', 'api', 'favourite_set', 'photo', %s, """
                """'{"value": true}')""",
                (project, photos['b']),
            )
        return await erase(*args, **kwargs)

    monkeypatch.setattr(undo, 'erase_photos', label_then_erase)
    report = await h.undo(
        store.import_id, remove_images=True, job_id=_undo_job(project), created_classes={}
    )

    assert (report.images_deleted, report.images_kept) == (1, 1)
    left = {k for (k,) in _rows('SELECT photo_key FROM photos WHERE project_id = %s', project)}
    assert left == {photos['b']}
