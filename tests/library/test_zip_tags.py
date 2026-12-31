"""Tags in the copies of a library zip (plan 17 section 9, card CQ4), offline: the job with a fake front and a folder
store. What the front writes into a copy (ExifTool, one run per copy) is proven against the real ExifTool in
``engine/crates/op_media/tests/export_real.rs`` and ``engine/crates/op_api/tests/front/photo_export_copy.rs``; here the
rules are: which copy is asked for, with which tags and position, for which photos, and what the zip and its manifest
say.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.clients.photo_path_errors import PhotoPathError
from src.db.repos import library_zip as zip_repo
from src.db.repos.library_sidecars import SidecarRow
from src.domain.sidecar_tags import ExportTemplate
from src.services.library import export_tags, zip_job, zip_redaction, zip_tags
from tests._fake_args import fake_job_context
from tests.library._zip_world import (
    PROJECT_KEY,
    SOURCE_BYTES,
    Ctx,
    build_world,
    manifest_of,
    read_zip,
    res,
)


if TYPE_CHECKING:
    from pathlib import Path

LOCAL = dt.datetime(2024, 5, 1, 10, 0, 0, tzinfo=dt.UTC).replace(
    tzinfo=None
)  # the served local time is naive
UTC = dt.datetime(2024, 5, 1, 8, 0, 0, tzinfo=dt.UTC).replace(
    tzinfo=None
)  # as photo_state serves it
BURNED = b'burned picture bytes'


def _row(key: int, **changes: Any) -> SidecarRow:
    base: dict[str, Any] = {
        'photo_key': key,
        'storage_key': f'source/photos/{key}.jpg',
        'taken_local': LOCAL,
        'taken_utc': UTC,
        'lat': 48.123_456,
        'lon': -122.987_654,
        'altitude_m': 30.0,
        'title': f'Title {key}',
        'caption': None,
        'favourite': False,
        'pick': 'none',
    }
    return SidecarRow(**{**base, **changes})


class World:
    """The zip world of ``_zip_world`` with the served values of the tags, and the people the reads would find."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: dict[int, str]):
        self.base = build_world(tmp_path, monkeypatch, names)
        self.rows: dict[int, SidecarRow] = {k: _row(k) for k in (1, 2, 3)}
        self.paths: dict[int, list[str]] = {}
        self.faces: dict[int, list[tuple[str, tuple[float, ...]]]] = {}
        self.context = export_tags.ExportContext(
            faces_on=True, faces_action='show', face_regions_export=False
        )
        self.sources: dict[int, Any] = {}
        self.row_reads = 0

        async def rows(_s: Any, keys: Any) -> list[SidecarRow]:
            self.row_reads += 1
            return [self.rows[k] for k in sorted(keys) if k in self.rows]

        async def paths(_s: Any, _p: Any, keys: Any) -> dict[int, list[str]]:
            return {k: self.paths[k] for k in keys if k in self.paths}

        async def faces(_s: Any, _p: Any, keys: Any) -> dict[int, Any]:
            return {k: self.faces[k] for k in keys if k in self.faces}

        async def sizes(_s: Any, _p: Any, keys: Any) -> dict[int, tuple[int, int, int]]:
            return dict.fromkeys(keys, (80, 60, 1))

        async def context(*_a: Any, **_k: Any) -> export_tags.ExportContext:
            return self.context

        async def sources(*_a: Any, **_k: Any) -> dict[int, Any]:
            return dict(self.sources)

        monkeypatch.setattr(zip_tags.sidecar_repo, 'sidecar_rows', rows)
        monkeypatch.setattr(zip_tags.metadata_repo, 'keyword_paths', paths)
        monkeypatch.setattr(export_tags.faces_repo, 'named_faces', faces)
        monkeypatch.setattr(export_tags.faces_repo, 'photo_sizes', sizes)
        monkeypatch.setattr(zip_job.export_tags, 'read_context', context)
        monkeypatch.setattr(zip_redaction, 'slice_sources', sources)

    @property
    def front(self) -> Any:
        return self.base.front

    def burned(self, key: int) -> zip_redaction.Burned:
        stored = f'store/projects/{PROJECT_KEY}/derived/exports/outbound/{key}/{key}/full.jpg'
        self.base.store.reserve_path(stored).write_bytes(BURNED)
        return zip_redaction.Burned(stored, '.jpg')

    async def run(self, location: str = 'keep', **params: Any) -> Any:
        return await zip_job.run_zip_job(
            fake_job_context(Ctx({'location': location, 'sidecars': False, **params}))
        )

    def asked_for(self, photo: int) -> Any:
        found = [i for i in self.front.asked if i.key.endswith(self._tail(photo))]
        assert len(found) == 1, found
        return found[0]

    def _tail(self, photo: int) -> str:
        burned = self.sources.get(photo)
        return burned.key if burned else self.base.files[photo].storage_key


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch, {1: 'IMG_1.jpg', 2: 'IMG_2.heic', 3: 'IMG_3.jpg'})


def _names(z: Any) -> list[str]:
    return [n for n in z.namelist() if n != 'manifest.json']


def _all_sent_text(world: World) -> str:
    """Everything the front was asked to write into a copy or a sidecar, as text."""
    asked = [(i.tags, i.position) for i in world.front.asked]
    return json.dumps(asked, default=str)


# --- the original is never touched --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_originals_sha256_is_unchanged_after_an_export_with_every_option_on(
    world: World,
) -> None:
    before = {
        k: hashlib.sha256(world.base.store.open_read(f.storage_key).read()).hexdigest()
        for k, f in world.base.files.items()
    }
    world.paths = {1: ['Travel/Portugal']}
    for location in ('keep', 'coarse', 'drop', 'strip'):
        world.front.asked.clear()
        await world.run(location, sidecars=True, embed_tags=True, raw_sidecars=True)
    after = {
        k: hashlib.sha256(world.base.store.open_read(f.storage_key).read()).hexdigest()
        for k, f in world.base.files.items()
    }
    assert after == before
    assert all(
        world.base.store.open_read(f.storage_key).read() == SOURCE_BYTES[k]
        for k, f in world.base.files.items()
    )


# --- the tags ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_keep_zip_writes_the_tags_and_the_stored_position_into_a_copy_of_each_photo(
    world: World,
) -> None:
    world.paths = {1: ['Travel/Portugal']}
    world.rows[1] = _row(1, favourite=True, caption='A caption')
    world.rows[2] = _row(2, pick='reject')
    done = await world.run('keep')
    one = world.asked_for(1)
    assert one.location == 'keep'
    assert one.tags['MWG:Keywords'] == 'Portugal'
    assert one.tags['XMP-lr:HierarchicalSubject'] == 'Travel|Portugal'
    assert one.tags['XMP-dc:Title'] == 'Title 1'
    assert one.tags['MWG:Description'] == 'A caption'
    assert one.tags['XMP-xmp:Rating'] == '5'
    assert one.tags['ExifIFD:DateTimeOriginal'] == '2024:05:01 10:00:00'
    assert one.tags['ExifIFD:OffsetTimeOriginal'] == '+02:00'
    assert one.position == {'latitude': 48.123456, 'longitude': -122.987654, 'altitude_m': 30.0}
    assert world.asked_for(2).tags['XMP-xmp:Rating'] == '-1', 'a reject is -1'
    assert 'XMP-xmp:Rating' not in world.asked_for(3).tags
    z = read_zip(world.base, done)
    assert b'|tags=' in z.read('IMG_1.jpg')
    assert all(f['tags'] for f in manifest_of(z)['files'])


@pytest.mark.asyncio
async def test_the_template_is_in_every_copy_and_empty_fields_are_not_written(
    world: World,
) -> None:
    world.context = export_tags.ExportContext(
        True, 'show', False, ExportTemplate(creator='Bob Smith', rights='(c) Bob', credit=' ')
    )
    await world.run('keep')
    tags = world.asked_for(1).tags
    assert tags['XMP-dc:Creator'] == 'Bob Smith'
    assert tags['XMP-dc:Rights'] == '(c) Bob'
    assert 'XMP-photoshop:Credit' not in tags
    assert 'XMP-xmpRights:UsageTerms' not in tags


@pytest.mark.asyncio
async def test_a_coarse_zip_rounds_the_position_and_a_drop_zip_writes_none(world: World) -> None:
    await world.run('coarse')
    assert world.asked_for(1).position == {'latitude': 48.12, 'longitude': -122.99}
    world.front.asked.clear()
    await world.run('drop')
    assert world.asked_for(1).position is None
    assert world.asked_for(1).tags['XMP-dc:Title'] == 'Title 1'


@pytest.mark.asyncio
async def test_with_embed_tags_off_no_tag_is_asked_for(world: World) -> None:
    await world.run('keep', embed_tags=False)
    assert world.front.asked == [], 'keep with nothing to write is the original, no copy'
    await world.run('coarse', embed_tags=False)
    assert {i.tags for i in world.front.asked} == {None}


@pytest.mark.asyncio
async def test_a_strip_zip_writes_no_tag_and_no_sidecar_even_with_every_option_on(
    world: World,
) -> None:
    world.paths = {1: ['Travel/Portugal']}
    world.base.files[3] = zip_repo.PhotoFile(
        3, uuid.uuid4(), world.base.files[3].storage_key, 'IMG_3.cr2', 5
    )
    done = await world.run('strip', sidecars=True, embed_tags=True, raw_sidecars=True)
    assert {i.location for i in world.front.asked} == {'strip'}
    assert all(not i.tags and not i.position for i in world.front.asked)
    assert world.front.sidecars_written == 0
    assert not any(n.endswith('.xmp') for n in read_zip(world.base, done).namelist())


# --- people --------------------------------------------------------------------------------------


NAMED: dict[int, list[tuple[str, tuple[float, ...]]]] = {
    1: [('Ann Smith', (0.1, 0.1, 0.3, 0.4))],
    2: [('Bob', (0.2, 0.2, 0.4, 0.5))],
}


@pytest.mark.asyncio
async def test_names_and_regions_are_written_only_with_faces_on_and_the_exports_action_show(
    world: World,
) -> None:
    world.faces = NAMED
    world.context = export_tags.ExportContext(True, 'show', True)
    await world.run('keep')
    tags = world.asked_for(1).tags
    assert tags['XMP-iptcExt:PersonInImage'] == 'Ann Smith'
    assert 'Name=Ann Smith' in tags['XMP-mwg-rs:RegionInfo']
    world.front.asked.clear()
    world.context = export_tags.ExportContext(True, 'show', False)
    await world.run('keep')
    tags = world.asked_for(1).tags
    assert tags['XMP-iptcExt:PersonInImage'] == 'Ann Smith'
    assert 'XMP-mwg-rs:RegionInfo' not in tags, 'regions need the library setting'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'context',
    [
        export_tags.ExportContext(False, 'show', True),
        export_tags.ExportContext(True, 'blur', True),
        export_tags.ExportContext(True, 'hide', True),
    ],
    ids=['faces_off', 'blur', 'hide'],
)
async def test_no_person_name_or_region_is_in_any_entry_or_sidecar_when_the_rules_say_no(
    world: World, context: export_tags.ExportContext
) -> None:
    world.faces = NAMED
    world.context = context
    done = await world.run('keep', sidecars=True)
    sent = _all_sent_text(world)
    for name in ('Ann Smith', 'Bob', 'PersonInImage', 'RegionInfo'):
        assert name not in sent
    z = read_zip(world.base, done)
    assert all(b'Ann Smith' not in z.read(n) for n in z.namelist())
    assert world.front.sidecars_written > 0, 'the sidecars are made, with no names'


@pytest.mark.asyncio
async def test_a_burned_entry_is_the_source_and_blur_or_hide_writes_no_name_into_it(
    world: World,
) -> None:
    world.faces = NAMED
    world.context = export_tags.ExportContext(True, 'blur', True)
    world.sources = {1: world.burned(1)}
    done = await world.run('keep')
    item = world.asked_for(1)
    assert item.key == world.sources[1].key, 'the copy is made of the burned picture'
    assert 'XMP-iptcExt:PersonInImage' not in item.tags
    assert item.position == {'latitude': 48.123456, 'longitude': -122.987654, 'altitude_m': 30.0}
    assert BURNED[::-1] in read_zip(world.base, done).read('IMG_1.jpg')


# --- a burned source -----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('choice', 'expected'),
    [
        ('keep', {'latitude': 48.123456, 'longitude': -122.987654, 'altitude_m': 30.0}),
        ('coarse', {'latitude': 48.12, 'longitude': -122.99}),
        ('drop', None),
        ('strip', None),
    ],
)
async def test_a_burned_source_gets_a_position_only_from_the_stored_one_under_keep_or_coarse(
    world: World, choice: str, expected: Any
) -> None:
    world.sources = {1: world.burned(1)}
    await world.run(choice)
    asked = [i for i in world.front.asked if i.key == world.sources[1].key]
    if choice == 'strip':
        assert asked == [], 'a burned picture holds no tag and a strip adds none'
        return
    assert len(asked) == 1
    assert asked[0].position == expected
    assert asked[0].tags['XMP-dc:Title'] == 'Title 1'


@pytest.mark.asyncio
async def test_a_burned_picture_with_nothing_to_add_is_packed_as_it_is(world: World) -> None:
    world.sources = {1: world.burned(1)}
    world.rows.pop(1)
    done = await world.run('keep')
    assert all(i.key != world.sources[1].key for i in world.front.asked)
    assert read_zip(world.base, done).read('IMG_1.jpg') == BURNED


# --- formats and sidecars ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_raw_gets_a_sidecar_and_is_never_a_copy_while_a_dng_and_a_heic_get_tags_inside(
    world: World,
) -> None:
    for key, name in ((1, 'IMG_1.cr2'), (2, 'IMG_2.dng'), (3, 'IMG_3.heic')):
        f = world.base.files[key]
        world.base.files[key] = zip_repo.PhotoFile(
            key, f.image_id, f.storage_key, name, f.size_bytes
        )
    done = await world.run('keep')
    assert {i.key for i in world.front.asked} == {
        world.base.files[2].storage_key,
        world.base.files[3].storage_key,
    }, 'the RAW is never written to'
    z = read_zip(world.base, done)
    assert z.read('IMG_1.cr2') == SOURCE_BYTES[1], 'the RAW is its own bytes'
    assert 'IMG_1.cr2.xmp' in z.namelist()
    assert not any(n.startswith(('IMG_2.dng.xmp', 'IMG_3.heic.xmp')) for n in z.namelist())
    world.front.asked.clear()
    done = await world.run('keep', raw_sidecars=False)
    assert 'IMG_1.cr2.xmp' not in read_zip(world.base, done).namelist()


@pytest.mark.asyncio
async def test_a_format_with_no_place_for_tags_is_packed_as_it_is(world: World) -> None:
    f = world.base.files[1]
    world.base.files[1] = zip_repo.PhotoFile(
        1, f.image_id, f.storage_key, 'IMG_1.gif', f.size_bytes
    )
    done = await world.run('keep')
    assert all(i.key != f.storage_key for i in world.front.asked)
    assert read_zip(world.base, done).read('IMG_1.gif') == SOURCE_BYTES[1]


@pytest.mark.asyncio
async def test_the_served_rows_are_read_once_per_slice_not_once_per_photo(world: World) -> None:
    await world.run('keep', sidecars=True)
    assert world.row_reads == 1


# --- a share never carries a tag -------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['keep', 'coarse', 'drop', 'strip'])
async def test_a_share_zip_holds_no_person_name_and_no_keyword_in_any_entry(
    world: World, choice: str
) -> None:
    world.faces = NAMED
    world.paths = {1: ['Travel/Portugal'], 2: ['Travel/Portugal']}
    world.sources = {2: world.burned(2)}
    ctx = Ctx({'location': choice, 'sidecars': True, 'embed_tags': True})
    order = await zip_job._ordered(fake_job_context(ctx), uuid.uuid4())
    result = await zip_job._write_zip(
        fake_job_context(ctx),
        uuid.uuid4(),
        PROJECT_KEY,
        order,
        choice,
        share=True,
    )
    z = read_zip(world.base, SimpleNamespace(result=res(result)) if False else result)
    sent = _all_sent_text(world)
    for planted in ('Ann Smith', 'Portugal', 'Title 1'):
        assert planted not in sent
        assert all(planted.encode() not in z.read(n) for n in z.namelist())
    assert world.front.sidecars_written == 0
    assert all(not i.tags for i in world.front.asked)


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['not_written', 'unreadable'])
async def test_a_sidecar_that_could_not_be_packed_is_counted_in_the_manifest(
    world: World, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    write = world.front.sidecar

    async def sidecar(project_key: int, items: Any) -> list[Any]:
        answers = await write(project_key, items)
        if fault == 'not_written':
            answers[0] = PhotoPathError(items[0].key, 'failed', 'unavailable')
        else:
            world.base.store.delete_prefix(f'store/{items[0].destination}')
        return answers

    monkeypatch.setattr(world.front, 'sidecar', sidecar)
    done = await world.run('keep', sidecars=True)
    z = read_zip(world.base, done)
    manifest = manifest_of(z)
    sidecars = {f['name']: f['sidecar'] for f in manifest['files']}
    assert sorted(v is None for v in sidecars.values()) == [False, False, True]
    assert all(v is None or v == f'{name}.xmp' for name, v in sidecars.items())
    assert manifest['n_sidecars_not_written'] == 1
    assert res(done)['left_out'] == 0


@pytest.mark.asyncio
async def test_a_zip_with_every_sidecar_it_was_to_get_counts_none_missing(world: World) -> None:
    done = await world.run('keep', sidecars=True)
    assert 'n_sidecars_not_written' not in manifest_of(read_zip(world.base, done))


# --- ExifTool cannot write the tags -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_keep_copy_that_cannot_take_tags_is_the_original_and_is_counted(
    world: World,
) -> None:
    world.front.failing_tags = True
    done = await world.run('keep')
    z = read_zip(world.base, done)
    assert z.read('IMG_1.jpg') == SOURCE_BYTES[1]
    manifest = manifest_of(z)
    assert manifest['n_tags_not_embedded'] == 3
    assert not any(f['tags'] for f in manifest['files'])
    assert res(done)['left_out'] == 0


@pytest.mark.asyncio
async def test_a_coarse_copy_that_cannot_take_tags_is_made_again_without_them_never_the_original(
    world: World,
) -> None:
    world.front.failing_tags = True
    done = await world.run('coarse')
    z = read_zip(world.base, done)
    assert all(z.read(n).startswith(b'coarse:') for n in _names(z))
    assert all(SOURCE_BYTES[k] not in z.read(n) for n in _names(z) for k in SOURCE_BYTES)
    assert manifest_of(z)['n_tags_not_embedded'] == 3


@pytest.mark.asyncio
async def test_a_coarse_photo_whose_place_could_not_be_rewritten_is_left_out(world: World) -> None:
    world.front.fail = {world.base.files[1].storage_key}
    done = await world.run('coarse')
    assert res(done)['left_out'] == 1
    z = read_zip(world.base, done)
    assert all(SOURCE_BYTES[1] not in z.read(n) for n in z.namelist())
