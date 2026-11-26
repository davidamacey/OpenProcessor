"""The ``current`` pointer: a symlink on a folder store, one small object on a bucket, and the four
readers that must agree on both."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.fake_bucket import FakeBucketClient, use_bucket_store

from src.services.curation import export_retention
from src.services.curation.export import resolve_current_export_dir
from src.services.curation.export_current import (
    current_artifact_key,
    current_folder,
    flip_current,
    publish_export,
    read_current,
)
from src.services.curation.export_models import SingleClassExportProfile
from src.services.curation.export_single_class import resolve_current_single_class_dir
from src.services.curation.export_support import export_path, export_store, exports_key


if TYPE_CHECKING:
    from pathlib import Path

MULTI, SINGLE = '20260101T000000Z', '20260102T000000Z'
PREFIX = 'projects/1/derived/exports'


@pytest.fixture(params=['local', 'bucket'])
def backend(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> FakeBucketClient | None:
    if request.param == 'local':
        request.getfixturevalue('export_store')
        return None
    client, _scratch = use_bucket_store(monkeypatch, tmp_path)
    return client


def _make_export(backend: FakeBucketClient | None, *parts: str) -> None:
    """An export folder with a manifest, in the store the test runs on."""
    if backend is None:
        folder = export_path(exports_key(*parts), write=True)
        folder.mkdir(parents=True)
        (folder / 'manifest.json').write_text('{}')
    else:
        backend.objects[f'{PREFIX}/{"/".join(parts)}/manifest.json'] = b'{}'


def test_no_pointer_reads_as_none_and_the_folder_lookup_is_file_not_found(
    backend: FakeBucketClient | None,
) -> None:
    link = exports_key('current')
    assert read_current(export_store(), link) is None
    with pytest.raises(FileNotFoundError):
        current_folder(link)
    with pytest.raises(FileNotFoundError):
        resolve_current_export_dir()


def test_flip_then_read_gives_the_folder_name(backend: FakeBucketClient | None) -> None:
    _make_export(backend, MULTI)
    link = exports_key('current')

    flip_current(export_store(), link, MULTI)

    assert read_current(export_store(), link) == MULTI
    if backend is None:
        assert export_path(link).is_symlink()  # the local store keeps its symlink
        assert 'current.json' not in {p.name for p in export_path(link).parent.iterdir()}
    else:
        assert backend.objects[f'{PREFIX}/current.json'] == b'{"target": "%s"}' % MULTI.encode()
        assert backend.names('put_object') == [f'{PREFIX}/current.json']


def test_a_flip_replaces_the_target(backend: FakeBucketClient | None) -> None:
    _make_export(backend, MULTI)
    _make_export(backend, SINGLE)
    link = exports_key('current')
    flip_current(export_store(), link, MULTI)
    flip_current(export_store(), link, SINGLE)
    assert read_current(export_store(), link) == SINGLE


@pytest.mark.parametrize('name', ['', '.', '..', 'a/b', '..\\x'])
def test_a_flip_to_a_name_that_is_not_one_folder_is_refused(
    backend: FakeBucketClient | None, name: str
) -> None:
    with pytest.raises(ValueError, match='names no export folder'):
        flip_current(export_store(), exports_key('current'), name)


@pytest.mark.parametrize('body', [b'not json', b'[]', b'{"target": 7}', b'{"target": "../x"}'])
def test_a_damaged_pointer_is_an_error_never_no_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: bytes
) -> None:
    client, _scratch = use_bucket_store(monkeypatch, tmp_path)
    client.objects[f'{PREFIX}/current.json'] = body
    with pytest.raises(ValueError, match='current pointer'):
        read_current(export_store(), exports_key('current'))


def test_the_four_readers_agree_on_both_stores(
    backend: FakeBucketClient | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_export(backend, MULTI)
    _make_export(backend, 'regions', SINGLE)
    flip_current(export_store(), exports_key('current'), MULTI)
    flip_current(export_store(), exports_key('regions', 'current'), SINGLE)
    monkeypatch.setattr(export_retention, '_run_export_dirs', set)
    monkeypatch.setattr(export_retention, 'active_bakeoff_specs', list)

    assert resolve_current_export_dir().name == MULTI
    assert resolve_current_single_class_dir(SingleClassExportProfile(name='regions')).name == SINGLE
    assert export_retention.collect_export_pins() == {MULTI}
    assert current_artifact_key('manifest.json') == exports_key(MULTI, 'manifest.json')


def test_a_current_export_that_lacks_the_artifact_is_named_not_served(
    backend: FakeBucketClient | None,
) -> None:
    from src.services.curation.export_current import ArtifactMissingError

    _make_export(backend, MULTI)
    flip_current(export_store(), exports_key('current'), MULTI)
    with pytest.raises(ArtifactMissingError) as raised:
        current_artifact_key('class_registry.json')
    assert raised.value.export_name == MULTI


def test_publishing_on_a_folder_store_sends_nothing_and_keeps_the_folder(
    export_store: Path,
) -> None:
    folder = export_path(exports_key(MULTI), write=True)
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text('{}')

    publish_export(folder, exports_key(MULTI), replace=True)

    assert (folder / 'manifest.json').is_file()
