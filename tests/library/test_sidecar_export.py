"""The XMP sidecar export: the tag values of a photo, the one key rule, the guards and the job's
chunks.

The files themselves are written by ExifTool in the Rust front and read back with ``exiftool`` by
the front's tests (``engine/crates/op_media/tests/sidecar_real.rs``, ``engine/crates/op_api/tests/front/
photo_sidecar.rs``): Python never starts ExifTool, so the literals below are the ones those tests
write and read back.
"""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.photo_path import SidecarWritten
from src.clients.photo_path_errors import PhotoPathError
from src.core.exceptions import RequestRejectedError
from src.db.repos.library_sidecars import SidecarRow
from src.domain.sidecar_tags import (
    REGION_TAG,
    NotASourceKeyError,
    sidecar_key,
    sidecar_relative,
    sidecar_tags,
    tags_wire,
)
from src.schemas.curation.library_metadata import SidecarExportRequest
from src.services.erasure import files
from src.services.library import export_tags
from src.services.library.metadata import sidecars
from src.tasks.runtime.context import JobResult, Paused


def _naive(year: int, month: int, day: int, hour: int, minute: int, second: int) -> dt.datetime:
    """``photo_state`` holds naive times (local and UTC)."""
    return dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.UTC).replace(tzinfo=None)


LOCAL = _naive(2020, 1, 2, 3, 4, 5)
UTC = _naive(2020, 1, 2, 1, 4, 5)
ORIGIN = '6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11'
"""The public id of the exporting library: the sidecar names it, so a library knows its own export."""


def _tags(**over: object) -> dict[str, list[str]]:
    base: dict[str, object] = {
        'origin': ORIGIN,
        'taken_local': LOCAL,
        'taken_utc': UTC,
        'lat': 48.123456789,
        'lon': -122.987654321,
        'altitude_m': 12.5,
        'title': 'Sunset at the pier',
        'caption': 'Line one\nline two',
        'keyword_paths': ['Places/Coast/Pier', 'Pier'],
        'location_policy': 'store',
    }
    base.update(over)
    return sidecar_tags(**base)  # type: ignore[arg-type]


def test_every_field_is_a_tag_value_in_the_form_exiftool_takes() -> None:
    assert _tags() == {
        'XMP-exif:DateTimeOriginal': ['2020:01:02 03:04:05+02:00'],
        'XMP-photoshop:DateCreated': ['2020:01:02 03:04:05+02:00'],
        'XMP-exif:GPSLatitude': ['48.12345679'],
        'XMP-exif:GPSLongitude': ['-122.98765432'],
        'XMP-exif:GPSAltitude': ['12.500'],
        'XMP-exif:GPSAltitudeRef': ['0'],
        'XMP-dc:Title': ['Sunset at the pier'],
        'XMP-dc:Description': ['Line one\nline two'],
        'XMP-dc:Subject': ['Pier'],
        'XMP-lr:HierarchicalSubject': ['Pier', 'Places|Coast|Pier'],
        'XMP-xmp:CreatorTool': ['OpenProcessor'],
        'XMP-xmp:Identifier': [f'openprocessor:{ORIGIN}'],
    }


def test_the_sidecar_names_its_maker_and_the_library_it_came_from() -> None:
    tags = _tags(title=None, caption=None, keyword_paths=[], lat=None)
    assert tags['XMP-xmp:CreatorTool'] == ['OpenProcessor']
    assert tags['XMP-xmp:Identifier'] == [f'openprocessor:{ORIGIN}']
    assert tags_wire(tags)['XMP-xmp:CreatorTool'] == 'OpenProcessor'


def test_the_offset_is_part_of_the_date_and_a_negative_one_and_an_unknown_one_are_written() -> None:
    west = _tags(taken_utc=_naive(2020, 1, 2, 8, 34, 5))
    assert west['XMP-exif:DateTimeOriginal'] == ['2020:01:02 03:04:05-05:30']
    floating = _tags(taken_utc=None)
    assert floating['XMP-exif:DateTimeOriginal'] == ['2020:01:02 03:04:05']
    fraction = _tags(taken_local=LOCAL.replace(microsecond=120000), taken_utc=None)
    assert fraction['XMP-exif:DateTimeOriginal'] == ['2020:01:02 03:04:05.12']


def test_an_altitude_below_sea_level_is_its_size_with_reference_one() -> None:
    tags = _tags(altitude_m=-12.5)
    assert tags['XMP-exif:GPSAltitude'] == ['12.500']
    assert tags['XMP-exif:GPSAltitudeRef'] == ['1']


def test_the_location_policy_decides_what_leaves_the_library() -> None:
    assert not [t for t in _tags(location_policy='drop') if 'GPS' in t]
    coarse = _tags(location_policy='store_coarse')
    assert coarse['XMP-exif:GPSLatitude'] == ['48.12000000']
    assert coarse['XMP-exif:GPSLongitude'] == ['-122.99000000']
    assert 'XMP-exif:GPSAltitude' not in coarse
    assert _tags(lat=None)['XMP-dc:Title'] == ['Sunset at the pier']
    assert not [t for t in _tags(lat=None) if 'GPS' in t]


def test_a_photo_with_nothing_to_say_has_no_tags_and_blank_text_is_left_out() -> None:
    empty = sidecar_tags(
        taken_local=None,
        taken_utc=None,
        lat=None,
        lon=None,
        altitude_m=None,
        title='  ',
        caption=None,
        keyword_paths=[],
        location_policy='store',
        origin=ORIGIN,
    )
    assert empty == {}, 'a marker alone is no sidecar'
    blanks = _tags(title=' ', caption='', keyword_paths=[' / '])
    assert not {'XMP-dc:Title', 'XMP-dc:Description', 'XMP-dc:Subject'} & set(blanks)


def test_a_favourite_has_no_tag() -> None:
    assert not [t for t in _tags() if 'avourite' in t or 'Rating' in t]


def test_a_single_value_goes_over_the_wire_as_text_and_a_list_as_a_list() -> None:
    wire = tags_wire(_tags(keyword_paths=['A/B', 'C']))
    assert wire['XMP-dc:Title'] == 'Sunset at the pier'
    assert wire['XMP-dc:Subject'] == ['B', 'C']
    assert wire['XMP-lr:HierarchicalSubject'] == ['A|B', 'C']


@pytest.mark.parametrize(
    ('source', 'relative'),
    [
        ('source/photos/2024/c.jpg', 'sidecars/photos/2024/c.jpg.xmp'),
        ('source/project_state/x/uploads/a.jpg', 'sidecars/project_state/x/uploads/a.jpg.xmp'),
    ],
)
def test_the_sidecar_key_is_one_rule_that_erasure_follows(source: str, relative: str) -> None:
    assert sidecar_relative(source) == relative
    assert sidecar_key(12, source) == f'projects/12/derived/{relative}'
    assert files._sidecar(source) == [f'sidecar:{relative}']


@pytest.mark.parametrize(
    'key', ['photos/a.jpg', 'store/projects/12/originals/ab/cd', 'source/', 'source/rootonly']
)
def test_a_key_that_is_not_a_photo_below_a_source_root_has_no_sidecar(key: str) -> None:
    with pytest.raises(NotASourceKeyError):
        sidecar_relative(key)
    assert files._sidecar(key) == []


# --------------------------------------------------------------- the service and the job


def _row(key: int, storage: str, **over: Any) -> SidecarRow:
    base: dict[str, Any] = {
        'photo_key': key,
        'storage_key': storage,
        'taken_local': LOCAL,
        'taken_utc': UTC,
        'lat': None,
        'lon': None,
        'altitude_m': None,
        'title': None,
        'caption': None,
    }
    base.update(over)
    return SidecarRow(**base)


def test_items_are_made_for_source_photos_with_something_to_write_and_the_rest_is_skipped() -> None:
    rows = [
        _row(1, 'source/photos/a.jpg', title='A'),
        _row(2, 'store/projects/12/originals/ab/cd', title='uploaded copy'),
        _row(3, 'source/photos/b.jpg', taken_local=None, taken_utc=None),
        _row(4, 'source/photos/c.jpg'),
    ]
    items, skipped = sidecars.build_items(12, rows, {4: ['Trip/Lisbon']}, 'store', ORIGIN)
    assert items[0].tags['XMP-xmp:Identifier'] == f'openprocessor:{ORIGIN}'
    assert [i.key for i in items] == ['source/photos/a.jpg', 'source/photos/c.jpg']
    assert items[0].destination == 'projects/12/derived/sidecars/photos/a.jpg.xmp'
    assert items[0].tags['XMP-dc:Title'] == 'A'
    assert items[1].tags['XMP-lr:HierarchicalSubject'] == 'Trip|Lisbon'
    assert skipped == 2


@pytest.mark.asyncio
async def test_a_sidecar_beside_the_original_is_refused_and_starts_no_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_job(*_a: Any, **_k: Any) -> None:
        raise AssertionError('a job was started')

    monkeypatch.setattr(sidecars, 'start_job', no_job)
    body = SidecarExportRequest(destination='beside_original')
    with pytest.raises(RequestRejectedError) as refused:
        await sidecars.start_export(object(), object(), body)  # type: ignore[arg-type]
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'sidecars_beside_disabled'


class _Ctx:
    def __init__(self, params: dict[str, Any], resume: dict[str, Any] | None = None) -> None:
        self.params = params
        self.resume_from = resume
        self.project_id = 'p'
        self.checkpoints: list[dict[str, Any]] = []
        self.pause_after: int | None = None

    def cancelled(self) -> bool:
        return False

    def paused(self) -> bool:
        return self.pause_after is not None and len(self.checkpoints) >= self.pause_after

    @asynccontextmanager
    async def session(self):
        yield object()

    async def checkpoint(self, cursor: dict[str, Any]) -> None:
        self.checkpoints.append(cursor)

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


class _Front:
    def __init__(self, fail: set[str] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.items: list[Any] = []
        self.fail = fail or set()

    async def sidecar(self, project_key: int, items: Any) -> list[Any]:
        assert project_key == 7
        self.calls.append([i.key for i in items])
        self.items.extend(items)
        return [
            PhotoPathError(i.key, 'failed', 'busy')
            if i.key in self.fail
            else SidecarWritten(i.key, i.destination, 100)
            for i in items
        ]


@pytest.fixture
def job_world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    edited = list(range(1, 1201))  # 1,200 edited photos: lists of 512, 512, 176
    world = SimpleNamespace(front=_Front(), edited=edited, chunks=[], export=False)

    @asynccontextmanager
    async def bound(_ctx: Any):
        yield 'project'

    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return 'store', 1

    async def project(_session: Any, _id: Any) -> Any:
        return SimpleNamespace(lock_key=7)

    async def edited_keys(_s: Any, _p: Any, after: int, limit: int) -> list[int]:
        found = [k for k in world.edited if k > after][:limit]
        world.chunks.append(found)
        return found

    async def rows(_s: Any, keys: Any) -> list[SidecarRow]:
        return [_row(k, f'source/photos/{k}.jpg', title=f't{k}') for k in keys]

    async def no_keywords(*_a: Any) -> dict[int, list[str]]:
        return {}

    async def no_faces(*_a: Any) -> dict[int, Any]:
        return {}

    async def context(*_a: Any) -> export_tags.ExportContext:
        return export_tags.ExportContext(
            faces_on=True, faces_action='show', face_regions_export=world.export
        )

    monkeypatch.setattr(sidecars, 'bound_job_project', bound)
    monkeypatch.setattr(sidecars, 'read_location_policy', policy)
    monkeypatch.setattr(sidecars, 'get_by_id', project)
    monkeypatch.setattr(sidecars.export_tags, 'read_context', context)
    monkeypatch.setattr(sidecars.faces_repo, 'named_faces', no_faces)
    monkeypatch.setattr(sidecars, 'get_photo_path_client', lambda: world.front)
    monkeypatch.setattr(sidecars.repo, 'edited_photo_keys', edited_keys)
    monkeypatch.setattr(sidecars.repo, 'sidecar_rows', rows)
    monkeypatch.setattr(sidecars.metadata_repo, 'keyword_paths', no_keywords)
    return world


@pytest.mark.asyncio
async def test_the_job_walks_every_edited_photo_in_lists_of_512_and_checkpoints_each(
    job_world: SimpleNamespace,
) -> None:
    ctx = _Ctx({'selection': None, 'max_key': 1200})
    result = await sidecars.run_job(ctx)  # type: ignore[arg-type]
    assert isinstance(result, JobResult)
    assert result.result == {'written': 1200, 'skipped': 0, 'failed': 0}
    assert [len(c) for c in job_world.front.calls] == [512, 512, 176]
    assert [c['after'] for c in ctx.checkpoints] == [512, 1024, 1200]


@pytest.mark.asyncio
async def test_a_pause_stops_after_a_list_and_a_resume_continues_after_the_checkpoint(
    job_world: SimpleNamespace,
) -> None:
    first = _Ctx({'selection': None, 'max_key': None})
    first.pause_after = 1
    assert isinstance(await sidecars.run_job(first), Paused)  # type: ignore[arg-type]
    assert len(job_world.front.calls) == 1
    again = _Ctx({'selection': None, 'max_key': None}, resume=first.checkpoints[-1])
    result = await sidecars.run_job(again)  # type: ignore[arg-type]
    assert isinstance(result, JobResult)
    assert result.result == {'written': 1200, 'skipped': 0, 'failed': 0}
    assert job_world.front.calls[1][0] == 'source/photos/513.jpg'
    assert sum(len(c) for c in job_world.front.calls) == 1200


@pytest.mark.asyncio
async def test_a_photo_the_front_refused_is_counted_failed_and_the_job_ends_with_errors(
    job_world: SimpleNamespace,
) -> None:
    job_world.front.fail = {'source/photos/3.jpg'}
    job_world.edited = [1, 2, 3]
    result = await sidecars.run_job(_Ctx({'selection': None, 'max_key': None}))  # type: ignore[arg-type]
    assert isinstance(result, JobResult)
    assert result.result == {'written': 2, 'skipped': 0, 'failed': 1}
    assert result.with_errors is True


@pytest.mark.asyncio
async def test_a_photo_ingested_after_the_job_started_is_not_exported(
    job_world: SimpleNamespace,
) -> None:
    result = await sidecars.run_job(_Ctx({'selection': None, 'max_key': 600}))  # type: ignore[arg-type]
    assert isinstance(result, JobResult)
    assert result.result == {'written': 600, 'skipped': 0, 'failed': 0}


@pytest.fixture
def faces_world(job_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Photo 1 edited, photo 2 only holds a named face (stored 8 x 6, no orientation)."""
    job_world.edited = [1]

    async def named_keys(_s: Any, _p: Any, after: int, limit: int) -> list[int]:
        return [k for k in (2,) if k > after][:limit]

    async def named_faces(_s: Any, _p: Any, keys: Any) -> dict[int, Any]:
        return {k: [('Ann, B', (0.1, 0.2, 0.3, 0.5))] for k in keys if k == 2}

    async def sizes(_s: Any, _p: Any, keys: Any) -> dict[int, tuple[int, int, int]]:
        return dict.fromkeys(keys, (8, 6, 1))

    monkeypatch.setattr(sidecars.faces_repo, 'named_photo_keys', named_keys)
    monkeypatch.setattr(sidecars.faces_repo, 'named_faces', named_faces)
    monkeypatch.setattr(sidecars.faces_repo, 'photo_sizes', sizes)
    return job_world


@pytest.mark.asyncio
async def test_with_the_export_on_a_named_face_alone_gets_a_sidecar_with_its_region_list(
    faces_world: SimpleNamespace,
) -> None:
    faces_world.export = True
    result = await sidecars.run_job(_Ctx({'selection': None, 'max_key': None}))  # type: ignore[arg-type]
    assert isinstance(result, JobResult)
    assert faces_world.front.calls == [['source/photos/1.jpg', 'source/photos/2.jpg']]
    by_key = {i.key: i.tags for i in faces_world.front.items}
    region = by_key['source/photos/2.jpg'][REGION_TAG]
    assert region.startswith('{AppliedToDimensions={W=8,H=6,Unit=pixel},RegionList=[{Area=')
    assert 'Name=Ann|, B' in region
    assert REGION_TAG not in by_key['source/photos/1.jpg']


@pytest.mark.asyncio
async def test_with_the_export_off_no_region_is_written_and_a_named_face_alone_is_not_walked(
    faces_world: SimpleNamespace,
) -> None:
    result = await sidecars.run_job(_Ctx({'selection': None, 'max_key': None}))  # type: ignore[arg-type]
    assert isinstance(result, JobResult)
    assert faces_world.front.calls == [['source/photos/1.jpg']]
    assert all(REGION_TAG not in i.tags for i in faces_world.front.items)
