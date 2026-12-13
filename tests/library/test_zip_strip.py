"""The zip's fourth choice (``strip``) and the share settings of the zip job (chapter 15, lane L-MX).

A share never downloads more than it shows: a share zip has no sidecar, numbered entry names unless the
choice is ``keep``, and a manifest of counts. Its ``coarse`` and ``drop`` copies are ExifTool allow-list
copies (``allow_list`` on the copy request); the owner's own zip keeps its place-only copies.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.library_sidecars import SidecarRow
from src.domain import export_words as words
from src.schemas.curation.library_tidy import ZipChoice, ZipExportRequest
from src.services.library import zip_export, zip_job, zip_tags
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
    from types import SimpleNamespace


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    return build_world(
        tmp_path,
        monkeypatch,
        {1: 'C:\\Users\\Bob Smith\\Anna and Bob wedding.JPG', 2: 'IMG_1.heic', 3: '../x/IMG_3.jpg'},
    )


async def _share(world: SimpleNamespace, params: dict[str, Any]) -> tuple[Any, Ctx]:
    ctx = Ctx(params)
    order = await zip_job._ordered(ctx, uuid.uuid4())  # type: ignore[arg-type]
    result = await zip_job._write_zip(
        ctx,  # type: ignore[arg-type]
        uuid.uuid4(),
        PROJECT_KEY,
        order,
        str(params['location']),
        share=True,
    )
    return result, ctx


# --- the fourth choice ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'allowed'),
    [
        ('store', ('keep', 'coarse', 'drop', 'strip')),
        ('store_coarse', ('coarse', 'drop', 'strip')),
        ('drop', ('drop', 'strip')),
    ],
)
def test_the_zip_offers_four_choices_and_removing_more_is_always_allowed(
    policy: str, allowed: tuple[str, ...]
) -> None:
    choices = zip_export.choices_for(policy)
    assert [c.value for c in choices] == ['keep', 'coarse', 'drop', 'strip']
    assert [c.value for c in choices if c.allowed] == list(allowed)
    strip = choices[-1]
    assert (strip.label, strip.allowed) == ('Only the picture', True)
    assert strip.reason is None
    assert 'color profile' in strip.help


def test_a_strip_request_is_valid_and_has_no_sidecar_policy_because_it_writes_none() -> None:
    body = ZipExportRequest.model_validate(
        {'parts': [{'image_ids': [str(uuid.uuid4())]}], 'location': 'strip'}
    )
    assert body.location == 'strip'
    assert ZipChoice(value='strip', label='x', help='y', allowed=True, reason=None).value == 'strip'
    assert 'strip' not in zip_tags.POLICY_OF_CHOICE


@pytest.mark.asyncio
async def test_a_strip_job_asks_the_front_for_a_strip_copy_of_each_photo(
    world: SimpleNamespace,
) -> None:
    world.policy = 'drop'
    ctx = Ctx({'location': 'strip', 'sidecars': False})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    assert {i.location for i in world.front.asked} == {'strip'}
    assert len(world.front.asked) == 3
    z = read_zip(world, result)
    assert all(z.read(n).startswith(b'strip:') for n in z.namelist() if n != 'manifest.json')
    assert all(
        original not in z.read(n) for n in z.namelist() for original in SOURCE_BYTES.values()
    )


@pytest.mark.asyncio
async def test_a_strip_photo_that_could_not_be_prepared_is_left_out_never_packed_as_it_was(
    world: SimpleNamespace,
) -> None:
    world.front.fail = {world.files[1].storage_key}
    ctx = Ctx({'location': 'strip', 'sidecars': False})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    assert result.with_errors
    assert res(result)['left_out'] == 1
    z = read_zip(world, result)
    assert all(SOURCE_BYTES[1] not in z.read(n) for n in z.namelist())
    assert len([n for n in z.namelist() if n != 'manifest.json']) == 2


# --- the allow-list copies of a share ------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['coarse', 'drop', 'strip'])
async def test_a_share_asks_for_allow_list_copies_and_the_owner_for_place_only_ones(
    world: SimpleNamespace, choice: str
) -> None:
    await _share(world, {'location': choice, 'sidecars': False})
    assert {i.allow_list for i in world.front.asked} == {True}
    world.front.asked.clear()
    await zip_job.run_zip_job(Ctx({'location': choice, 'sidecars': False}))  # type: ignore[arg-type]
    assert {i.allow_list for i in world.front.asked} == {
        False
    }  # a strip is one in the front itself


# --- the share settings of the zip job ------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['coarse', 'drop', 'strip'])
async def test_a_share_zip_has_no_sidecar_numbered_names_and_a_manifest_of_counts(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    async def rows(_session: Any, keys: Any) -> list[SidecarRow]:
        return [
            SidecarRow(k, world.files[k].storage_key, None, None, None, None, None, f'T{k}', None)
            for k in keys
        ]

    async def paths(*_a: Any) -> dict[int, list[str]]:
        return {}

    monkeypatch.setattr(zip_tags.sidecar_repo, 'sidecar_rows', rows)
    monkeypatch.setattr(zip_tags.metadata_repo, 'keyword_paths', paths)
    result, _ctx = await _share(world, {'location': choice, 'sidecars': True})
    z = read_zip(world, result)
    assert sorted(z.namelist()) == [
        'manifest.json',
        'photo-1.heic',
        'photo-2.jpg',
        'photo-3.jpg',
    ]
    assert not any(n.endswith('.xmp') for n in z.namelist())
    assert world.front.sidecars_written == 0
    manifest = manifest_of(z)
    assert manifest['n_files'] == 3
    assert manifest['n_left_out'] == 0
    assert set(manifest) == {'made_at', 'location', 'n_files', 'n_left_out'}
    text = z.read('manifest.json').decode()
    for photo in world.files.values():
        assert str(photo.image_id) not in text
    assert 'wedding' not in text
    assert 'sidecar' not in text


@pytest.mark.asyncio
async def test_a_share_zip_with_keep_names_its_entries_by_one_base_name_rule(
    world: SimpleNamespace,
) -> None:
    result, _ctx = await _share(world, {'location': 'keep', 'sidecars': True})
    z = read_zip(world, result)
    assert sorted(z.namelist()) == [
        'Anna and Bob wedding.JPG',
        'IMG_1.heic',
        'IMG_3.jpg',
        'manifest.json',
    ]
    assert world.front.asked == []
    assert not any(n.endswith('.xmp') for n in z.namelist())
    assert set(manifest_of(z)) == {'made_at', 'location', 'n_files', 'n_left_out'}


@pytest.mark.asyncio
async def test_a_share_photo_that_could_not_be_prepared_is_counted_not_named(
    world: SimpleNamespace,
) -> None:
    world.front.fail = {world.files[1].storage_key}
    result, _ctx = await _share(world, {'location': 'drop', 'sidecars': False})
    z = read_zip(world, result)
    manifest = manifest_of(z)
    assert manifest['n_files'] == 2
    assert manifest['n_left_out'] == 1
    assert str(world.files[1].image_id) not in z.read('manifest.json').decode()
    assert res(result)['left_out'] == 1
    assert result.with_errors


def test_the_share_sentence_for_left_out_photos_says_why_and_does_not_point_at_a_manifest() -> None:
    sentence = words.state_sentence(
        'completed_with_errors', n_photos=20, progress_photos=20, left_out=12, share=True
    )
    assert sentence.startswith('12 photos could not be prepared with fewer details')
    assert 'manifest' not in sentence
    owner = words.state_sentence(
        'completed_with_errors', n_photos=20, progress_photos=20, left_out=12
    )
    assert 'manifest' in owner


@pytest.mark.asyncio
async def test_the_owners_own_zip_keeps_its_names_and_its_sidecars(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def rows(_session: Any, keys: Any) -> list[SidecarRow]:
        return [
            SidecarRow(k, world.files[k].storage_key, None, None, None, None, None, f'T{k}', None)
            for k in keys
        ]

    async def paths(*_a: Any) -> dict[int, list[str]]:
        return {}

    monkeypatch.setattr(zip_tags.sidecar_repo, 'sidecar_rows', rows)
    monkeypatch.setattr(zip_tags.metadata_repo, 'keyword_paths', paths)
    ctx = Ctx({'location': 'keep', 'sidecars': True})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    z = read_zip(world, result)
    assert 'Anna and Bob wedding.JPG.xmp' in z.namelist()
    assert 'image_id' in z.read('manifest.json').decode()
