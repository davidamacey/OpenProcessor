"""The finish phase of an ingest request opens a bounded number of database transactions.

Every photo used to open its own: a lookup, the content claim, two pending-row writes, the
placement, the ``crop.created`` events, and a class create per detector label (about 4 to 6 per
photo, each ending in a COMMIT that waits for the WAL). A batch now opens the lookup and one
transaction of the record per commit group (photos, items, vectors, pending marks and events).

The counting seam is the session factory (``async_session_factory``, patched in every module that
imported it) over the in-memory record (``_record_fake``): one session is one pool checkout and
one transaction, whatever the code runs inside it.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _content_fake import offline_files

from curation.ingest_fakes import (
    FakePEEncoder,
    FakeTritonPool,
    _attach_engine,
    _jpeg_bytes,
    bound_recipe,
)
from curation.ingest_session_fakes import Sessions, count_sessions
from src.config import CurationConfig, DetectionProfile
from src.domain.class_registry import ClassRegistryFile
from src.domain.content_ref import imohash_hex
from src.services.clustering import assign
from src.services.curation import ingest_finish, ingest_index
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_policy import IngestPolicy
from src.services.near_duplicates.content_key import content_image_id
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch, record_rows: Record) -> Sessions:
    return count_sessions(monkeypatch, record_rows)


class _Ensurer:
    """Stands in for the registry write; every call is one transaction (it yields, as a real one
    does, so racing photos would each reach it)."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    async def __call__(self, *args: Any) -> Any:
        wanted = args[0] if isinstance(args[0], list) else [(args[0], args[1])]
        await asyncio.sleep(0.01)
        self.calls.append(list(wanted))
        found = {name: (100 + i, name) for i, (name, _label) in enumerate(wanted)}
        return found if isinstance(args[0], list) else found[args[0]]


def _service(tmp_path: Path, ensurer: Any = None) -> CurationIngestService:
    labels = tmp_path / 'labels.txt'
    labels.write_text('gadget\nwidget\n')
    profile = DetectionProfile(
        name='item',
        detector_model='proposer',
        assigns_class=False,
        labels_path=str(labels),
        input_size=320,
        batch_limit=8,
    )

    class Registry:
        classes: list[Any] = []

        def get(self, _class_id: int) -> None:
            return None

    detections = [(0.05, 0.05, 0.6, 0.6, 0.9, 1), (0.1, 0.6, 0.4, 0.9, 0.8, 0)]
    triton = FakeTritonPool(detections)
    svc = CurationIngestService(
        triton_pool=triton,
        registry=fake_as(ClassRegistryFile, Registry()),
        profile=profile,
        pe_encoder=FakePEEncoder(),
        config=CurationConfig(),
        policy=IngestPolicy(),
        class_ensurer=ensurer,
        recipe=bound_recipe(),
    )
    _attach_engine(svc, triton, detections)
    return svc


@pytest.fixture(autouse=True)
def _labels_inside_the_model_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))


async def _ingest(tmp_path: Path, n: int, ensurer: Any = None, *, seed0: int = 1) -> Any:
    svc = _service(tmp_path, ensurer)
    images = [_jpeg_bytes(seed=seed0 + i) for i in range(n)]
    result = await svc.ingest_batch(offline_files(images), [f'/p/{i}.jpg' for i in range(n)])
    assert [r.status for r in result.results] == ['success'] * n
    return result


async def _ingest_again(tmp_path: Path, n: int) -> Any:
    svc = _service(tmp_path)
    images = [_jpeg_bytes(seed=1 + i) for i in range(n)]
    return await svc.ingest_batch(offline_files(images), [f'/p/{i}.jpg' for i in range(n)])


@pytest.mark.asyncio
async def test_sessions_per_batch_do_not_grow_with_the_photos(
    sessions: Sessions, tmp_path: Path, record_rows: Record
) -> None:
    await _ingest(tmp_path, 8)
    small = sessions.opened
    sessions.opened = 0
    result = await _ingest(tmp_path, 32, seed0=100)
    assert len(record_rows.photos) == 40
    assert sum(r.n_crops for r in result.results) == 64
    # the lookup and one transaction per commit group (at most 3, the events inside): at most 4,
    # however many photos (the formula of ingest_finish; tests/curation/test_ingest_flow.py pins
    # it with an engine that answers one photo at a time)
    assert small <= 4
    assert sessions.opened <= 4
    assert sessions.peak == 1  # one connection at a time, not one per photo


@pytest.mark.asyncio
async def test_a_batch_creates_each_missing_class_once_in_one_call(
    sessions: Sessions, tmp_path: Path
) -> None:
    ensurer = _Ensurer()
    await _ingest(tmp_path, 32, ensurer)
    assert [sorted(call) for call in ensurer.calls] == [
        [('gadget', 'gadget'), ('widget', 'widget')]
    ]


@pytest.mark.asyncio
async def test_a_second_batch_does_not_create_the_class_again(
    sessions: Sessions, tmp_path: Path
) -> None:
    ensurer = _Ensurer()
    svc = _service(tmp_path, ensurer)
    for round_ in range(2):
        images = [_jpeg_bytes(seed=100 * round_ + i + 1) for i in range(4)]
        await svc.ingest_batch(offline_files(images), [f'/p/{round_}-{i}.jpg' for i in range(4)])
    assert len(ensurer.calls) == 1


@pytest.mark.asyncio
async def test_a_failed_group_transaction_falls_back_to_one_transaction_per_photo(
    sessions: Sessions, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_rows: Record
) -> None:
    from sqlalchemy.exc import IntegrityError

    from src.services.curation import ops_metrics

    images = [_jpeg_bytes(seed=i + 1) for i in range(5)]
    refused = content_image_id(imohash_hex(images[2]))
    real_insert = record_rows.insert_photos

    async def insert(session: Any, project: Any, rows: Any) -> dict[str, int]:
        if any(row.image_id == refused for row in rows):
            raise IntegrityError('INSERT INTO photos', {}, Exception('refused'))
        return await real_insert(session, project, rows)

    monkeypatch.setattr(ingest_index, 'insert_photos', insert)
    counted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        ops_metrics,
        'count_batch_fallback',
        lambda stage, exc: counted.append((stage, type(exc).__name__)),
    )
    monkeypatch.setattr(ingest_index, 'count_batch_fallback', ops_metrics.count_batch_fallback)
    svc = _service(tmp_path)
    result = await svc.ingest_batch(offline_files(images), [f'/p/{i}.jpg' for i in range(5)])

    assert [r.status for r in result.results] == [
        'success',
        'success',
        'failed',
        'success',
        'success',
    ]
    assert result.results[2].error_kind == 'bulk_index'
    assert len(record_rows.photos) == 4  # the refused photo wrote nothing
    assert refused not in {ids[0] for level, ids, _ in record_rows.pending if level == 'image'}
    # one count per commit group that fell back; how many groups the committer cuts depends on how
    # many photos wait in its inbox (at most three, ingest_finish.py)
    assert 1 <= len(counted) <= 3
    assert set(counted) == {('claim', 'IntegrityError')}
    assert result.summary.failed == 1
    assert result.summary.successful == 4


@pytest.mark.asyncio
async def test_a_pool_timeout_of_the_group_transaction_is_not_retried_per_photo(
    sessions: Sessions, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_rows: Record
) -> None:
    from sqlalchemy.exc import TimeoutError as PoolTimeoutError

    calls: list[int] = []

    async def busy(*_args: Any) -> Any:
        calls.append(1)
        raise PoolTimeoutError('QueuePool limit reached')

    monkeypatch.setattr(ingest_index, 'lock_imohashes', busy)
    svc = _service(tmp_path)
    with pytest.raises(PoolTimeoutError):
        await svc.ingest_batch(offline_files([_jpeg_bytes(seed=1)]), ['/p/0.jpg'])
    assert calls == [1]
    assert record_rows.photos == {}


def test_the_placement_of_a_batch_equals_the_placement_of_each_photo() -> None:
    rng = np.random.default_rng(3)
    uids = tuple(uuid.uuid4() for _ in range(4))
    prototypes = assign.PrototypeSet(
        partition_id=uuid.uuid4(),
        uids=uids,
        matrix=rng.normal(size=(4, 8)).astype(np.float32),
        bands=assign.AssignBands(assign_min=0.1, review_min=-0.2, min_margin=0.05),
    )
    prototypes.matrix[:] /= np.linalg.norm(prototypes.matrix, axis=1, keepdims=True)
    vectors = rng.normal(size=(12, 8)).astype(np.float32)
    whole = assign.place_vectors(prototypes, vectors)
    each = [assign.place_vectors(prototypes, vectors[i : i + 1])[0] for i in range(12)]
    # The same prototype and the same band for every vector; the scores agree to float32 noise (a
    # matrix product rounds by block size).
    assert [w[0] for w in whole] == [e[0] for e in each]
    assert [x for w in whole for x in w[1:]] == pytest.approx(
        [x for e in each for x in e[1:]], abs=1e-6
    )


def test_photos_of_one_imohash_never_share_a_round() -> None:
    from src.services.curation.ingest_batch import _rounds

    hashes = ['a', 'b', 'a', 'c', 'a', 'b']
    assert _rounds([0, 1, 2, 3, 4, 5], hashes) == [[0, 1, 3], [2, 5], [4]]
    assert _rounds([], hashes) == []


@pytest.mark.asyncio
async def test_a_library_request_finishes_the_open_sidecar_imports_of_the_duplicates_it_answers(
    sessions: Sessions, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resend after a kill between the commit and the import answers ``duplicate``; the photos it
    names are the ones whose pending mark is looked for."""
    first = await _ingest(tmp_path, 2)
    stored = sorted(r.image_id for r in first.results)
    asked: list[tuple[uuid.UUID, list[str]]] = []
    project = uuid.uuid4()

    async def finish(bound: uuid.UUID, image_ids: list[str]) -> None:
        asked.append((bound, image_ids))

    async def bound() -> uuid.UUID:
        return project

    monkeypatch.setattr(ingest_finish, 'is_library', lambda: True)
    monkeypatch.setattr(ingest_finish, 'bound_project_id', bound)
    monkeypatch.setattr(ingest_finish, 'finish_pending', finish)
    again = await _ingest_again(tmp_path, 2)
    assert [r.status for r in again.results] == ['duplicate', 'duplicate']
    assert asked == [(project, stored)]
    asked.clear()
    monkeypatch.setattr(ingest_finish, 'is_library', lambda: False)
    await _ingest_again(tmp_path, 2)
    assert asked == []  # a workspace imports no sidecars


@pytest.mark.asyncio
async def test_a_single_photo_resend_finishes_its_open_sidecar_import_too(
    sessions: Sessions, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await _ingest(tmp_path, 1)
    asked: list[list[str]] = []

    async def finish(_bound: uuid.UUID, image_ids: list[str]) -> None:
        asked.append(image_ids)

    async def bound() -> uuid.UUID:
        return uuid.uuid4()

    monkeypatch.setattr(ingest_finish, 'is_library', lambda: True)
    monkeypatch.setattr(ingest_finish, 'bound_project_id', bound)
    monkeypatch.setattr(ingest_finish, 'finish_pending', finish)
    [file] = offline_files([_jpeg_bytes(seed=1)])
    again = await _service(tmp_path).ingest_one(file, '/p/0.jpg')
    assert again.status == 'duplicate'
    assert asked == [[first.results[0].image_id]]
