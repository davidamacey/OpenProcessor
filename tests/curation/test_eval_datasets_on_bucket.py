"""The bake-off's eval datasets with a bucket store: listed and resolved from manifest objects alone,
named to the evaluator by store key, downloaded by the evaluator into its own scratch folder.

The exporters write ``eval_summary`` into the manifest; the same counting function serves a folder
store, so a bucket listing and a folder listing give the same numbers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.fake_bucket import FakeBucketClient, files_under, use_bucket_store
from pydantic import ValidationError

from curation.bakeoff_router._helpers import make_export
from scripts.curation.bakeoff import bakeoff_runner
from scripts.curation.bakeoff.export_download import local_exports
from src.clients.storage import scratch as scratch_module
from src.clients.storage.scratch import ScratchSpaceError
from src.schemas.bakeoff.job_spec import JobDataset, JobQuantize
from src.services.curation import bakeoff_jobs, bakeoff_resolve, eval_datasets
from src.services.curation.export_current import flip_current
from src.services.curation.export_support import export_path, export_store, exports_key
from src.services.curation.export_test_split import (
    eval_summary,
    parse_eval_summary,
    tally_test_split,
)


if TYPE_CHECKING:
    from pathlib import Path

PREFIX = 'projects/1/derived/exports'  # an object key in the bucket
STORE_PREFIX = f'store/{PREFIX}'  # the same place as a store key
NAMES = ['alpha', 'beta', 'gamma']
ID_MAP = {1: 0, 2: 1, 5: 2}  # registry class id -> dense id


def _local_export(root: Path) -> Path:
    """Three test images (two with boxes, one background) of classes alpha and beta."""
    return make_export(
        root,
        'src_export',
        nc=3,
        names=NAMES,
        export_id_map=ID_MAP,
        test_labels={'img1': [0, 0, 1], 'img2': [1]},
        background=('img3',),
        train_labels={'tr1': [2]},
    )


def _put_export(
    client: FakeBucketClient, local: Path, *parts: str, manifest: dict[str, Any] | None
) -> None:
    """Upload ``local`` to the bucket as the export ``parts``; ``manifest`` is written last."""
    base = f'{PREFIX}/{"/".join(parts)}'
    for file in sorted(p for p in local.rglob('*') if p.is_file()):
        if file.name != 'manifest.json':
            client.put(f'{base}/{file.relative_to(local).as_posix()}', file.read_bytes())
    if manifest is not None:
        client.put(f'{base}/manifest.json', json.dumps(manifest).encode())


def _manifest(local: Path, **fields: Any) -> dict[str, Any]:
    return {
        'dataset_sha': 'd' * 64,
        'frozen_test_sha': 'f' * 16,
        'test_label_sha': 't' * 16,
        'exported_at': '2026-01-01T00:00:00+00:00',
        'eval_summary': eval_summary(local, NAMES, ID_MAP),
        **fields,
    }


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[FakeBucketClient, Path, Path]:
    client, scratch = use_bucket_store(monkeypatch, tmp_path)
    return client, scratch, _local_export(tmp_path / 'local')


# --- the one counting function ---------------------------------------------------------------


def test_the_eval_summary_is_the_test_split_counted_from_the_files(tmp_path: Path) -> None:
    local = _local_export(tmp_path)

    summary = eval_summary(local, NAMES, ID_MAP)

    assert summary['class_names'] == NAMES
    assert summary['export_id_map'] == {'1': 0, '2': 1, '5': 2}
    assert summary['test'] == {
        'images': 3,
        'objects': 4,
        'background_images': 1,
        'classes': [
            {'export_id': 0, 'objects': 2, 'images': 1},
            {'export_id': 1, 'objects': 2, 'images': 2},
        ],
    }
    parsed = parse_eval_summary({'eval_summary': summary})
    assert parsed is not None
    assert parsed.tally == tally_test_split(local)
    assert parsed.class_names == dict(enumerate(NAMES))
    assert parsed.export_id_map == ID_MAP


@pytest.mark.parametrize('manifest', [{}, {'eval_summary': None}, {'eval_summary': {'test': 1}}])
def test_a_manifest_without_a_readable_summary_has_none(manifest: dict[str, Any]) -> None:
    assert parse_eval_summary(manifest) is None


# --- the listing and the resolution read manifests only --------------------------------------


def test_the_listing_comes_from_manifest_objects_and_downloads_nothing(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, scratch, local = bucket
    # Only manifest objects exist: a listing that opened a label file or an image would fail.
    plates = _manifest(local, dataset_kind='single_class', exported_at='2026-01-02T00:00:00+00:00')
    for name, manifest in {
        '20260101T000000Z': _manifest(local),
        'plates/20260102T000000Z': plates,
        '20260103T000000Z': _manifest(local, eval_summary=None),
    }.items():
        client.put(f'{PREFIX}/{name}/manifest.json', json.dumps(manifest).encode())
    flip_current(export_store(), exports_key('current'), '20260101T000000Z')

    records = eval_datasets.list_eval_datasets('export')

    assert [r.id for r in records] == [
        'export:plates/20260102T000000Z',
        'export:20260101T000000Z',
    ]  # newest first; the export without a summary is skipped
    multi = records[1]
    assert (multi.dataset_kind, multi.is_current) == ('multi_class', True)
    assert records[0].dataset_kind == 'single_class'
    assert multi.store_key == f'{STORE_PREFIX}/20260101T000000Z'
    assert (multi.n_images, multi.n_objects, multi.n_background_images) == (3, 4, 1)
    assert multi.class_names == dict(enumerate(NAMES))
    assert [(c.name, c.registry_class_id, c.n_objects, c.n_images) for c in multi.classes] == [
        ('alpha', 1, 2, 1),
        ('beta', 2, 2, 2),
    ]
    assert (multi.test_label_sha, multi.frozen_test_sha, multi.sha_source) == (
        't' * 16,
        'f' * 16,
        'manifest',
    )
    assert client.downloads == []
    assert files_under(scratch) == []


def test_an_export_is_resolved_by_its_id_from_one_manifest(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, _scratch, local = bucket
    _put_export(client, local, 'plates', 'v1', manifest=_manifest(local))

    record = eval_datasets.resolve_dataset_id('export:plates/v1')

    assert (record.id, record.name, record.store_key) == (
        'export:plates/v1',
        'v1',
        f'{STORE_PREFIX}/plates/v1',
    )
    assert record.path == export_path(exports_key('plates', 'v1'))
    for unknown in ('export:plates', 'export:plates/missing', 'export:nothing'):
        with pytest.raises(eval_datasets.UnknownDatasetError):
            eval_datasets.resolve_dataset_id(unknown)
    assert client.downloads == []


def test_the_overlap_with_a_training_export_comes_from_key_listings(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, scratch, local = bucket
    train = make_export(
        local.parent, 'train_export', nc=1, test_labels={'x': [0]},
        train_labels={'img1': [0], 'other': [0]}, names=['alpha'],
    )  # fmt: skip
    _put_export(client, local, 'eval', manifest=_manifest(local))
    _put_export(client, train, 'trainset', manifest={})
    dataset = eval_datasets.resolve_dataset_id('export:eval')

    overlap = eval_datasets.train_test_overlap(export_path(exports_key('trainset')), dataset)

    assert overlap['n_images'] == 1  # img1 is a test image here and a train image there
    assert overlap['fraction'] == pytest.approx(1 / 3)
    assert client.downloads == []
    assert files_under(scratch) == []


def test_the_training_export_names_and_id_map_are_read_through_the_store(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, _scratch, local = bucket
    _put_export(client, local, 'trainset', manifest={})

    names, id_map = bakeoff_resolve._train_export_classes(export_path(exports_key('trainset')))

    assert names == dict(enumerate(NAMES))
    assert id_map == ID_MAP
    assert bakeoff_resolve._train_export_classes(None) == ({}, {})
    assert client.downloads == []


# --- the job spec names the export by key; the evaluator downloads it ------------------------


def test_a_job_dataset_and_a_quantize_block_name_exactly_one_location() -> None:
    common: dict[str, Any] = {
        'id': 'export:a',
        'dir_name': 'export__a',
        'test_label_sha': None,
        'frozen_test_sha': None,
        'eval_class_ids': [],
    }
    assert JobDataset(**common, path='/p').store_key is None
    assert JobDataset(**common, store_key='k').path is None
    for bad in ({}, {'path': '/p', 'store_key': 'k'}):
        with pytest.raises(ValidationError):
            JobDataset(**common, **bad)
    quant = {
        'run_id': 'r', 'model_key_prefix': 'run:r', 'checkpoint': 'c', 'imgsz': 64, 'calib_split': 'train',
        'n_calib': 1, 'formats': [], 'throughput': False, 'out_root': 'o', 'class_map_by_dataset': {},
    }  # fmt: skip
    assert JobQuantize(**quant, calib_store_key='k').calib_dataset is None
    with pytest.raises(ValidationError):
        JobQuantize(**quant)


def test_the_calibration_export_is_named_by_key_on_a_bucket(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, _scratch, local = bucket
    _put_export(client, local, 'eval', manifest=_manifest(local))
    first = eval_datasets.resolve_dataset_id('export:eval')
    trained = export_path(exports_key('trainset'))

    assert bakeoff_jobs._calibration_export(trained, first) == (None, f'{STORE_PREFIX}/trainset')
    assert bakeoff_jobs._calibration_export(None, first) == (None, f'{STORE_PREFIX}/eval')


def _spec_dataset(key: str, **fields: Any) -> dict[str, Any]:
    return {
        'id': 'export:eval',
        'dir_name': 'export__eval',
        'store_key': key,
        'path': None,
        **fields,
    }


def test_the_evaluator_downloads_into_its_own_scratch_folder_and_removes_it(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, scratch, local = bucket
    _put_export(client, local, 'eval', manifest=_manifest(local))
    key = f'{STORE_PREFIX}/eval'
    datasets = [_spec_dataset(key), {'id': 'external:x/y', 'path': '/sets/y', 'store_key': None}]
    quant: dict[str, Any] = {'calib_store_key': key}

    with local_exports('job1', datasets, quant):
        folder = scratch / 'jobs' / 'bakeoff-job1-0'
        assert datasets[0]['path'] == str(folder)
        assert quant['calib_dataset'] == str(folder)  # the same export is fetched once
        assert (folder / 'labels' / 'test' / 'img1.txt').is_file()
        assert (folder / 'manifest.json').is_file()
        assert datasets[1]['path'] == '/sets/y'

    assert files_under(scratch) == []
    assert client.downloads.count(f'{PREFIX}/eval/manifest.json') == 1


def test_the_evaluator_removes_its_scratch_folder_when_the_job_fails(
    bucket: tuple[FakeBucketClient, Path, Path],
) -> None:
    client, scratch, local = bucket
    _put_export(client, local, 'eval', manifest=_manifest(local))

    def failing_job() -> None:
        with local_exports('job2', [_spec_dataset(f'{STORE_PREFIX}/eval')], {}):
            assert files_under(scratch)
            raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        failing_job()

    assert files_under(scratch) == []


def test_the_evaluator_refuses_an_export_the_scratch_volume_cannot_hold(
    bucket: tuple[FakeBucketClient, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, scratch, local = bucket
    _put_export(client, local, 'eval', manifest=_manifest(local))
    monkeypatch.setattr(
        scratch_module.shutil, 'disk_usage', lambda _p: type('U', (), {'free': 10})()
    )

    with (
        pytest.raises(ScratchSpaceError),
        local_exports('job3', [_spec_dataset(f'{STORE_PREFIX}/eval')], {}),
    ):
        pytest.fail('the block must not run')

    assert client.downloads == []
    assert files_under(scratch) == []


def test_a_job_whose_export_is_missing_from_the_bucket_ends_in_an_error_status(
    bucket: tuple[FakeBucketClient, Path, Path], tmp_path: Path
) -> None:
    _client, scratch, _local = bucket
    spec = {
        'schema_version': 2,
        'job_id': 'job4',
        'profile': None,
        'out_dir': str(tmp_path / 'out'),
        'datasets': [_spec_dataset(f'{STORE_PREFIX}/gone')],
        'models': [],
        'quantize': None,
    }

    status = bakeoff_runner.run_job(spec)

    assert status['state'] == 'error'
    assert 'could not fetch the exports from the store' in status['error']
    assert files_under(scratch) == []


def test_a_label_only_export_counts_its_test_images_from_the_label_files(tmp_path: Path) -> None:
    """An export written without image copies keeps an empty ``images/test`` folder; its test
    images are the label files (a background image has an empty one), never zero."""
    labels = tmp_path / 'labels' / 'test'
    labels.mkdir(parents=True)
    (labels / 'a.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
    (labels / 'b.txt').write_text('1 0.5 0.5 0.2 0.2\n', encoding='utf-8')
    (labels / 'bg.txt').write_text('', encoding='utf-8')
    (tmp_path / 'images' / 'test').mkdir(parents=True)

    tally = tally_test_split(tmp_path)

    assert (tally.n_images, tally.n_background) == (3, 1)
