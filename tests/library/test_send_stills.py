"""The still phase of a send (plan 13 section 4.10, card VC7): the kept stills of the selected videos land in the
labeling project as photos and their boxes become its items.

Everything the phase calls is replaced by a recorder (the front, the ingest, the record, the engine), so the rules
are tested without a database: what is landed with which hash, which stage set the ingest is given, the provenance
rows, one engine call per still, who is bound when each write happens (isolation), the rules applied again per page,
and the counts. The real statements are in the tier ``tests/db`` and the live harness (pending the wave run).
"""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from jobs_fakes import FakeJobContext

from src.clients.photo_path import CopyItem, LandedCopy
from src.clients.photo_path_errors import PhotoPathError
from src.db.repos.video_still_reads import StillBoxRow, StillRow
from src.domain import video_keys
from src.domain.content_ref import ContentRef
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
from src.domain.wire_ids import to_wire
from src.services.curation.ingest_rerun import Replaces
from src.services.library.video import send_stills
from src.services.projects.combine.execute import LeaseLostError
from src.services.projects.combine.selection import SendSelection
from tests._fake_args import fake_project_record


if TYPE_CHECKING:
    from collections.abc import Sequence

LIB_ID, TARGET_ID = uuid.UUID(int=1), uuid.UUID(int=2)
LIBRARY = SimpleNamespace(id=LIB_ID, slug='lib', lock_key=10)
TARGET = SimpleNamespace(id=TARGET_ID, slug='cars', lock_key=20)
VIDEO_A, VIDEO_B = uuid.UUID(int=0xA), uuid.UUID(int=0xB)


def _box(source: str = 'object', **kw: Any) -> StillBoxRow:
    base: dict[str, Any] = {
        'source': source,
        'ordinal': 0,
        'track_no': 2 if source == 'object' else None,
        'class_name': 'Car',
        'analyser_id': 71 if source == 'object' else 72,
        'analyser_name': 'det_model' if source == 'object' else 'pose_model',
        'analyser_version': '',
        'box': (0.1, 0.2, 0.5, 0.6),
        'score': 0.9,
        'keypoints': (0.3, 0.3, 1.0) if source == 'pose' else None,
        'mask_polygon': None,
    }
    return StillBoxRow(**{**base, **kw})


def _still(
    photo_key: int,
    video: uuid.UUID,
    t_s: float,
    sha: str,
    *boxes: StillBoxRow,
    project_key: int = 10,
) -> StillRow:
    return StillRow(
        video_frame_key=100 * photo_key + int(t_s),
        photo_key=photo_key,
        video_image_id=video,
        t_s=t_s,
        still_key=video_keys.still_file(project_key, video, t_s),
        still_sha256=sha * 64,
        boxes=boxes or (_box(),),
    )


class _Ctx(FakeJobContext):
    def __init__(self, world: World, *, resume_from: Any = None) -> None:
        super().__init__(resume_from=resume_from)
        self._world = world
        self.lease_lost = False

    def lost(self) -> bool:
        return self.lease_lost

    async def client(self, name: str) -> Any:
        assert name == send_stills.INGEST_CLIENT
        return SimpleNamespace(service=self._world.service)


@dataclass
class World:
    """The fake front, ingest, record and engine of one test."""

    stills: list[StillRow] = field(default_factory=list)
    held: dict[str, tuple[int, str]] = field(default_factory=dict)
    land_fails: set[str] = field(default_factory=set)
    bound: str | None = None
    log: list[tuple[str, Any, str | None]] = field(default_factory=list)
    keys: int = 500

    def record(self, what: str, detail: Any = None) -> None:
        self.log.append((what, detail, self.bound))

    def calls(self, what: str) -> list[Any]:
        return [d for w, d, _ in self.log if w == what]

    def bound_during(self, what: str) -> set[str | None]:
        return {b for w, _, b in self.log if w == what}

    async def service(self) -> Any:
        return SimpleNamespace(recipe=None, name='service')


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()

    @contextlib.contextmanager
    def bind_project(record: Any) -> Any:
        before, w.bound = w.bound, record.slug
        try:
            yield
        finally:
            w.bound = before

    class _Sess:
        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *_a: object) -> None:
            return None

    @contextlib.asynccontextmanager
    async def project_tx(_session: object, project: uuid.UUID) -> Any:
        w.record('tx', project)
        yield

    async def stills_page(
        _s: Any, videos: Sequence[int], *, after: tuple[int, float], limit: int
    ) -> list[StillRow]:
        w.record('read', (sorted(videos), after))
        found = [r for r in w.stills if r.photo_key in videos and (r.photo_key, r.t_s) > after]
        return sorted(found, key=lambda r: (r.photo_key, r.t_s))[:limit]

    class _Front:
        async def land_copy(self, project_key: int, items: Sequence[CopyItem]) -> list[Any]:
            w.record('land', (project_key, list(items)))
            return [
                PhotoPathError(i.key, 'bad_key', 'bucket')
                if i.sha256 in w.land_fails
                else LandedCopy(
                    i.key,
                    f'landing/{project_key}/{i.sha256[:6]}',
                    ContentRef(4, 'a' * 32, i.sha256),
                )
                for i in items
            ]

    async def ingest_uploaded(request: Any, *, registry: Any, service_factory: Any) -> Any:
        w.record('ingest', request)
        service = await service_factory()
        w.record('ingest_service', service.recipe)
        results = []
        for p in request.photos:
            w.keys += 1
            w.held[p.sha256] = (w.keys, f'img-{w.keys}')
            results.append(SimpleNamespace(status='success', error=None, error_kind=None))
        return SimpleNamespace(results=results)

    async def photos_by_sha256(
        _s: Any, _p: uuid.UUID, shas: Sequence[bytes]
    ) -> dict[bytes, tuple[int, str]]:
        w.record('held', [s.hex() for s in shas])
        return {bytes.fromhex(sha): v for sha, v in w.held.items() if bytes.fromhex(sha) in shas}

    async def photos_by_image_ids(_s: Any, _p: uuid.UUID, ids: Sequence[str]) -> dict[str, Any]:
        return {i: SimpleNamespace(photo_key=0, image_id=i, storage_key=f'store/{i}') for i in ids}

    async def insert_provenance(_s: Any, project: uuid.UUID, rows: Sequence[Any]) -> int:
        w.record('provenance', (project, list(rows)))
        return len(rows)

    async def project_recipe(stages: Any = None) -> Any:
        w.record('recipe', stages)
        return ('recipe', stages)

    async def ensure_detector_classes(
        wanted: Sequence[tuple[str, str]],
    ) -> dict[str, tuple[int, str]]:
        w.record('classes', list(wanted))
        return {name: (7, label) for name, label in wanted}

    async def photo_file_for_key(key: str, *, dimensions: bool = False) -> Any:
        return SimpleNamespace(key=key)

    async def reprocess_context(
        _svc: Any, image_id: str, path: str, _file: Any, source: str, **kw: Any
    ) -> Any:
        return SimpleNamespace(
            image_id=image_id, width=kw['width'], height=kw['height'], gpu_frame=None
        )

    async def frame_for_items(_svc: Any, _file: Any, items: Sequence[Any], **_kw: Any) -> str:
        w.record('engine', len(items))
        return 'frame'

    async def index_items(_svc: Any, ctx: Any, items: list[Any], **kw: Any) -> Any:
        w.record('index', (ctx.image_id, items, kw))
        return SimpleNamespace(
            result=SimpleNamespace(status='success', error=None),
            crop_ids=[f'c{i}' for i in range(len(items))],
        )

    async def hold_source_photos(
        _s: Any, library: uuid.UUID, keys: Sequence[int], keep: Any = None
    ) -> set[int]:
        if keep is not None:  # the rules, asked again while the stills are named
            return set(await keep(_s, library, sorted(keys)))
        w.record('hold', sorted(keys))
        return set(keys)

    async def settle_stills(_target: Any, shas: Sequence[str]) -> None:
        w.record('settle', list(shas))

    ns = send_stills
    monkeypatch.setattr(ns, 'runs', SimpleNamespace(hold_source_photos=hold_source_photos))
    monkeypatch.setattr(ns, 'source_hold', SimpleNamespace(settle_stills=settle_stills))
    monkeypatch.setattr(ns, 'bind_project', bind_project)
    monkeypatch.setattr(ns, 'async_session_factory', lambda: _Sess)
    monkeypatch.setattr(ns, 'project_tx', project_tx)
    monkeypatch.setattr(ns, 'stills_page', stills_page)
    monkeypatch.setattr(ns, 'get_photo_path_client', lambda: _Front())
    monkeypatch.setattr(ns, 'ingest_uploaded', ingest_uploaded)
    monkeypatch.setattr(ns, 'photos_by_sha256', photos_by_sha256)
    monkeypatch.setattr(ns, 'photos_by_image_ids', photos_by_image_ids)
    monkeypatch.setattr(ns, 'insert_provenance', insert_provenance)
    monkeypatch.setattr(ns, 'project_recipe', project_recipe)
    monkeypatch.setattr(ns, 'ensure_detector_classes', ensure_detector_classes)
    monkeypatch.setattr(ns, 'photo_file_for_key', photo_file_for_key)
    monkeypatch.setattr(ns, 'oriented_size', lambda _file: (640, 360))
    monkeypatch.setattr(ns, 'reprocess_context', reprocess_context)
    monkeypatch.setattr(ns, 'frame_for_items', frame_for_items)
    monkeypatch.setattr(ns, 'index_items', index_items)
    monkeypatch.setattr(ns, 'get_class_registry', lambda: 'registry')
    monkeypatch.setattr(ns, 'photo_path_keys', SimpleNamespace(kept_location=lambda key: key))
    w.bound = LIBRARY.slug
    return w


def _selection(
    keep: Any = None, videos: tuple[int, ...] = (1, 2), *, include_items: bool = True
) -> SendSelection:
    return SendSelection(
        (), include_items=include_items, existing_target=True, video_keys=videos, keep=keep
    )


async def _send(
    world: World, send: SendSelection | None = None, ctx: _Ctx | None = None
) -> send_stills.StillCounts:
    return await send_stills.send_stills(
        ctx or _Ctx(world),
        library=fake_project_record(LIBRARY),
        target=fake_project_record(TARGET),
        send=send or _selection(),
        carry={'combined': {'images_copied': 3}},
    )


@pytest.mark.asyncio
async def test_two_stills_land_with_their_hash_and_ingest_with_detect_pose_and_prompts_off(
    world: World,
) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(1, VIDEO_A, 6.0, 'b')]
    counts = await _send(world)
    ((key, items),) = world.calls('land')
    assert key == 20
    assert [(i.key, i.sha256) for i in items] == [
        (s.still_key, s.still_sha256) for s in world.stills
    ]
    (request,) = world.calls('ingest')
    assert [p.sha256 for p in request.photos] == ['a' * 64, 'b' * 64]
    assert {p.extension for p in request.photos} == {'jpg'}
    assert request.run_id is not None
    stages = world.calls('recipe')[0]
    assert (stages.detect, stages.pose, stages.open_vocab) == (False, False, False)
    assert (counts.stills, counts.items, counts.failed) == (2, 2, 0)


@pytest.mark.asyncio
async def test_the_provenance_is_a_combine_row_naming_the_video_the_run_and_the_time(
    world: World,
) -> None:
    world.stills = [_still(1, VIDEO_A, 2.5, 'a')]
    ctx = _Ctx(world)
    await send_stills.send_stills(
        ctx,
        library=fake_project_record(LIBRARY),
        target=fake_project_record(TARGET),
        send=_selection(),
    )
    ((project, rows),) = world.calls('provenance')
    assert project == TARGET_ID
    (row,) = rows
    assert (row.kind, row.combine_job_id, row.origin_project_slug) == ('combine', ctx.job_id, 'lib')
    assert (row.origin_image_id, row.origin_t_s) == (to_wire(VIDEO_A), 2.5)
    assert (
        str(ctx.job_id) == world.calls('ingest')[0].run_id
    )  # the run tag the erasure matches the copy by


@pytest.mark.asyncio
async def test_each_box_is_an_item_of_its_still_with_one_engine_call_per_still(
    world: World,
) -> None:
    world.stills = [
        _still(
            1,
            VIDEO_A,
            2.0,
            'a',
            _box(),
            _box('pose', ordinal=0),
            _box(ordinal=1, box=(0.6, 0.6, 0.9, 0.9)),
        ),
        _still(1, VIDEO_A, 6.0, 'b', _box()),
    ]
    counts = await _send(world)
    assert world.calls('engine') == [3, 1]
    first, second = world.calls('index')
    items = first[1]
    assert [(i.det_source, i.box_detector) for i in items] == [
        (0, 'det_model'),
        (1, 'pose_model'),
        (0, 'det_model'),
    ]
    assert all(i.class_source == DETECTOR_CLASS_SOURCE and i.class_name == 'Car' for i in items)
    assert items[0].extra_fields == {'track_no': 2}
    assert items[1].extra_fields == {'keypoints': [0.3, 0.3, 1.0]}
    assert items[0].bbox_pixel == pytest.approx((64.0, 72.0, 320.0, 216.0))
    kw = first[2]
    assert kw['video_still'].analysers == {('det_model', None): 71, ('pose_model', None): 72}
    assert kw['replaces'] == Replaces(video_still=(71, 72))
    assert len(second[1]) == 1
    assert counts.items == 4


@pytest.mark.asyncio
async def test_a_class_is_asked_for_by_name_in_the_target(world: World) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a', _box(class_name='Traffic Light'))]
    await _send(world)
    assert world.calls('classes') == [[('traffic_light', 'Traffic Light')]]


@pytest.mark.asyncio
async def test_no_row_of_the_send_lands_in_the_library(world: World) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a')]
    await _send(world)
    for write in ('land', 'ingest', 'ingest_service', 'provenance', 'engine', 'index', 'classes'):
        assert world.bound_during(write) == {'cars'}, write
    assert world.bound_during('read') == {'lib'}
    scopes = [d for w, d, b in world.log if w == 'tx']
    assert set(scopes) <= {LIB_ID, TARGET_ID}
    # the writes of the target open its transaction, never the library's
    assert TARGET_ID in scopes
    assert {b for w, d, b in world.log if w == 'tx' and d == LIB_ID} == {'lib'}


@pytest.mark.asyncio
async def test_a_video_the_rules_no_longer_let_leave_is_left_out_and_counted(world: World) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(2, VIDEO_B, 2.0, 'b')]

    async def keep(_s: Any, project: uuid.UUID, keys: Sequence[int]) -> list[int]:
        assert project == LIB_ID
        return [k for k in keys if k == 1]

    counts = await _send(world, _selection(keep))
    ((_, items),) = world.calls('land')
    assert [i.sha256 for i in items] == ['a' * 64]
    assert counts.left_out == {2}
    assert counts.stills == 1


@pytest.mark.asyncio
async def test_a_still_the_front_cannot_land_is_counted_failed_and_the_others_go_on(
    world: World,
) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(1, VIDEO_A, 6.0, 'b')]
    world.land_fails = {'a' * 64}
    counts = await _send(world)
    assert (counts.stills, counts.failed) == (1, 1)
    (request,) = world.calls('ingest')
    assert [p.sha256 for p in request.photos] == ['b' * 64]


@pytest.mark.asyncio
async def test_a_still_key_that_is_not_the_librarys_own_is_refused_before_the_front_is_asked(
    world: World,
) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a', project_key=99)]
    counts = await _send(world)
    assert world.calls('land') == []
    assert (counts.stills, counts.failed) == (0, 1)


@pytest.mark.asyncio
async def test_a_resend_lands_nothing_again_and_replaces_the_items_of_the_origin(
    world: World,
) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a')]
    await _send(world)
    world.log.clear()
    counts = await _send(world)
    assert world.calls('land') == []
    assert world.calls('ingest') == []
    assert len(world.calls('index')) == 1
    assert world.calls('index')[0][2]['replaces'] == Replaces(video_still=(71,))
    assert counts.stills == 1


@pytest.mark.asyncio
async def test_a_send_with_no_video_reads_nothing(world: World) -> None:
    counts = await _send(world, _selection(videos=()))
    assert world.log == []
    assert (counts.stills, counts.items, counts.failed) == (0, 0, 0)


def test_the_selection_carries_its_videos_through_the_job_parameters() -> None:
    send = SendSelection((3, 4), include_items=True, existing_target=False, video_keys=(7, 9))
    again = SendSelection.from_params(send.to_params())
    assert (again.photo_keys, again.video_keys) == ((3, 4), (7, 9))
    older = {k: v for k, v in send.to_params().items() if k != 'video_keys'}
    assert SendSelection.from_params(older).video_keys == ()


@pytest.mark.asyncio
async def test_a_page_that_fails_after_a_photo_was_stored_still_names_it_in_the_provenance(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ingest commits photo by photo; one that raises after the first leaves a photo in the target. The row that
    names its video (what the erasure of the video finds it by) is written whatever happens to the rest."""
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(1, VIDEO_A, 6.0, 'b')]

    async def ingest_then_fail(request: Any, *, registry: Any, service_factory: Any) -> Any:
        first = request.photos[0]
        world.held[first.sha256] = (501, 'img-501')
        raise ConnectionError('the database went away')

    monkeypatch.setattr(send_stills, 'ingest_uploaded', ingest_then_fail)
    with pytest.raises(ConnectionError):
        await _send(world)
    ((_, rows),) = world.calls('provenance')
    assert [(r.photo_key, r.origin_t_s) for r in rows] == [(501, 2.0)]
    assert world.calls('index') == []


@pytest.mark.asyncio
async def test_a_job_that_lost_its_lease_writes_nothing_more(world: World) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a')]
    ctx = _Ctx(world)
    ctx.lease_lost = True
    with pytest.raises(LeaseLostError):
        await _send(world, ctx=ctx)
    for write in ('land', 'ingest', 'provenance', 'index', 'classes', 'read'):
        assert world.calls(write) == [], write


@pytest.mark.asyncio
async def test_the_cursor_and_the_counts_are_saved_after_each_page_and_progress_is_reported(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(send_stills, 'PAGE', 1)
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(1, VIDEO_A, 6.0, 'b')]
    ctx = _Ctx(world)
    await _send(world, ctx=ctx)
    saved = [
        (c['stills']['after'], [row[2] for row in c['stills'].get('landing', [])])
        for c in ctx.checkpoints
    ]
    assert saved == [
        ([0, -1.0], []),
        ([0, -1.0], [2.0]),  # the page being landed, kept until its provenance is written
        ([1, 2.0], []),
        ([1, 2.0], [6.0]),
        ([1, 6.0], []),
    ]
    last = ctx.checkpoints[-1]
    assert last['combined'] == {
        'images_copied': 3
    }  # the photo copy's report rides with every cursor
    assert (last['stills']['stills'], last['stills']['items']) == (2, 2)
    assert [call[0] for call in ctx.progress_calls] == [1, 2]
    assert {call[2] for call in ctx.progress_calls} == {send_stills.STAGE}


@pytest.mark.asyncio
async def test_a_resumed_job_starts_after_its_cursor_and_keeps_its_counts(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(send_stills, 'PAGE', 1)
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(1, VIDEO_A, 6.0, 'b')]
    saved = send_stills.StillCounts(stills=1, items=1, failed=0, left_out={9}).saved((1, 2.0))
    ctx = _Ctx(world, resume_from={'combined': {'images_copied': 3}, 'stills': saved})
    counts = await _send(world, ctx=ctx)
    assert world.calls('read')[0] == ([1, 2], (1, 2.0))
    ((_, items),) = world.calls('land')
    assert [i.sha256 for i in items] == ['b' * 64]
    assert (counts.stills, counts.items, counts.left_out) == (2, 2, {9})


@pytest.mark.asyncio
async def test_a_send_without_items_lands_bare_photos_and_makes_no_class_and_no_item(
    world: World,
) -> None:
    world.stills = [_still(1, VIDEO_A, 2.0, 'a'), _still(1, VIDEO_A, 6.0, 'b')]
    counts = await _send(world, _selection(include_items=False))
    assert len(world.calls('ingest')[0].photos) == 2
    assert len(world.calls('provenance')[0][1]) == 2  # still named by their video
    for made in ('classes', 'engine', 'index'):
        assert world.calls(made) == [], made
    assert (counts.stills, counts.items, counts.failed) == (2, 0, 0)


@pytest.mark.asyncio
async def test_the_classes_of_a_page_are_made_once_for_all_its_stills(world: World) -> None:
    world.stills = [
        _still(1, VIDEO_A, 2.0, 'a', _box(class_name='Car')),
        _still(1, VIDEO_A, 6.0, 'b', _box(class_name='Bus'), _box(class_name='Car', ordinal=1)),
    ]
    await _send(world)
    assert world.calls('classes') == [[('bus', 'Bus'), ('car', 'Car')]]


@pytest.mark.asyncio
async def test_stills_of_one_page_with_the_same_bytes_are_one_photo_and_the_first_carries_the_boxes(
    world: World,
) -> None:
    world.stills = [
        _still(1, VIDEO_A, 2.0, 'a', _box(class_name='Car')),
        _still(1, VIDEO_A, 6.0, 'a', _box(class_name='Bus')),
    ]
    counts = await _send(world)
    ((_, items),) = world.calls('land')
    assert [i.sha256 for i in items] == ['a' * 64]
    ((_image, boxes, _kw),) = world.calls('index')
    assert [i.class_name for i in boxes] == ['Car']
    assert (counts.stills, counts.items, counts.repeats, counts.failed) == (1, 1, 1, 0)
