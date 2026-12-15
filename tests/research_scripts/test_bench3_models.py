"""models.py: the pinned ONNX set, the stacks' manifests and the refusal to run on different weights."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.research.bench3 import models


if TYPE_CHECKING:
    from pathlib import Path


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _set(tmp_path: Path) -> Path:
    d = tmp_path / 'set'
    d.mkdir()
    entries = []
    for name in models.ONNX_PATHS:
        (d / f'{name}.onnx').write_bytes(name.encode())
        entries.append({'name': name, 'file': f'{name}.onnx', 'sha256': _sha(name.encode())})
    (d / 'manifest.json').write_text(json.dumps({'schema': 1, 'models': entries}))
    return d


def _tree(
    tmp_path: Path, name: str, onnx: dict[str, bytes] | None = None, plans: bool = True
) -> Path:
    wt = tmp_path / name
    for n, rel in models.ONNX_PATHS.items():
        f = wt / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes((onnx or {}).get(n, n.encode()))
    if plans:
        for plan in models.PLAN_SOURCES:
            f = wt / 'models' / plan / '1' / 'model.plan'
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b'plan-' + plan.encode())
    return wt


def test_the_set_is_verified_against_its_own_manifest(tmp_path: Path) -> None:
    pinned = models.verify_set(_set(tmp_path))
    assert pinned['scrfd_10g_bnkps'] == _sha(b'scrfd_10g_bnkps')


def test_a_file_that_differs_from_the_manifest_is_refused(tmp_path: Path) -> None:
    d = _set(tmp_path)
    (d / 'arcface_w600k_r50.onnx').write_bytes(b'tampered')
    with pytest.raises(models.ModelsError, match='differs from the manifest'):
        models.verify_set(d)


def test_an_asset_the_set_does_not_carry_is_refused(tmp_path: Path) -> None:
    d = _set(tmp_path)
    manifest = json.loads((d / 'manifest.json').read_text())
    manifest['models'] = manifest['models'][:1]
    (d / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(models.ModelsError, match='no asset'):
        models.verify_set(d)


def test_stack_a_gets_the_onnx_files_where_its_export_reads_them(tmp_path: Path) -> None:
    wt = tmp_path / 'a'
    wt.mkdir()
    models.seed(_set(tmp_path), wt, 'a')
    assert (wt / 'pytorch_models' / 'scrfd_10g_bnkps.onnx').read_bytes() == b'scrfd_10g_bnkps'
    assert (wt / 'models' / 'yolov11_small_end2end' / '1' / 'model.onnx').is_file()


def test_stack_b_gets_the_set_where_its_compose_mounts_it(tmp_path: Path) -> None:
    wt = tmp_path / 'b'
    wt.mkdir()
    models.seed(_set(tmp_path), wt, 'b')
    assert (wt / 'onnx_assets' / 'manifest.json').is_file()
    assert (wt / 'onnx_assets' / 'arcface_w600k_r50.onnx').is_file()


def test_stack_c_gets_the_onnx_where_its_export_container_reads_them_and_no_onnx_assets(
    tmp_path: Path,
) -> None:
    wt = tmp_path / 'c'
    wt.mkdir()
    models.seed(_set(tmp_path), wt, 'c')
    assert sorted(
        f.name for f in (wt / 'cache' / 'pytorch_models' / 'bench_onnx').iterdir()
    ) == sorted(f'{n}.onnx' for n in models.ONNX_PATHS)
    assert not (wt / 'onnx_assets').exists()  # v0.8 retired the mount


def test_the_conversion_table_names_one_converter_per_plan_model_and_a_release_url() -> None:
    lines = [x.split() for x in models.convert_lines()]
    assert [(f, m) for f, m, _, _ in lines] == [
        ('yolo', 'yolov11_small_trt_end2end'),
        ('scrfd', 'scrfd_10g_bnkps_uint8'),
        ('arcface', 'arcface_w600k_r50_uint8'),
    ]
    assert {m for _, m, _, _ in lines} == set(models.PLAN_SOURCES)
    assert all(url == f'{models.RELEASE_URL}/{asset}.onnx' for _, _, asset, url in lines)
    assert {asset for _, _, asset, _ in lines} == set(models.ONNX_PATHS)


def _staged(wt: Path, model: str, with_json: bool = True) -> None:
    folder = wt / models.C_STAGE / model / '1'
    folder.mkdir(parents=True)
    (folder / 'model.safetensors').write_bytes(b'w-' + model.encode())
    if with_json:
        (folder / 'model.json').write_text('{}')


def test_place_moves_each_whole_pair_into_the_repository_and_removes_the_stage(
    tmp_path: Path,
) -> None:
    wt = tmp_path / 'c'
    for _, model, _ in models.C_CONVERSIONS:
        _staged(wt, model)
    old = wt / 'models' / 'scrfd_10g_bnkps_uint8' / '1'
    old.mkdir(parents=True)
    (old / 'stale').write_text('x')
    models.place(wt)
    assert (
        wt / 'models' / 'yolov11_small_trt_end2end' / '1' / 'model.safetensors'
    ).read_bytes() == b'w-yolov11_small_trt_end2end'
    assert not (old / 'stale').exists()
    assert not (wt / models.C_STAGE).exists()


def test_place_refuses_a_pair_that_is_not_whole(tmp_path: Path) -> None:
    wt = tmp_path / 'c'
    _staged(wt, 'yolov11_small_trt_end2end', with_json=False)
    with pytest.raises(models.ModelsError, match=r'left no model\.json'):
        models.place(wt)


def _pinned(tmp_path: Path) -> dict[str, str]:
    return models.verify_set(_set(tmp_path))


def test_a_record_holds_onnx_and_plan_hashes(tmp_path: Path) -> None:
    doc = models.record('a', _tree(tmp_path, 'a'), '10.1.0', _pinned(tmp_path))
    assert doc['onnx']['scrfd_10g_bnkps'] == _sha(b'scrfd_10g_bnkps')
    plan = doc['plans']['arcface_w600k_r50_uint8']
    assert plan['sha256'] == _sha(b'plan-arcface_w600k_r50_uint8')
    assert plan['precision'] == 'fp16'
    assert doc['trt_version'] == '10.1.0'


def test_a_missing_plan_is_refused(tmp_path: Path) -> None:
    with pytest.raises(models.ModelsError, match='has not built'):
        models.record('a', _tree(tmp_path, 'a', plans=False), '10', _pinned(tmp_path))


def test_check_passes_when_a_and_b_hold_the_pinned_onnx(tmp_path: Path) -> None:
    pinned = _pinned(tmp_path)
    docs = [models.record(s, _tree(tmp_path, s), '10', pinned) for s in 'ab']
    assert models.check(docs) == []


def test_check_refuses_an_onnx_that_is_not_the_pinned_one(tmp_path: Path) -> None:
    pinned = _pinned(tmp_path)
    other = models.record(
        'a', _tree(tmp_path, 'a', onnx={'scrfd_10g_bnkps': b'downloaded elsewhere'}), '10', pinned
    )
    problems = models.check([other])
    assert problems == ['stack a: scrfd_10g_bnkps.onnx is not the pinned file']


def test_check_refuses_without_any_manifest() -> None:
    assert models.check([]) == ['no models manifest: run `up.sh models` for every stack']


def _c_tree(tmp_path: Path, source_sha: str) -> Path:
    wt = tmp_path / 'c'
    for plan in models.PLAN_SOURCES:
        f = wt / 'models' / plan / '1' / 'model.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(
            json.dumps(
                {
                    'source': {'sha256': source_sha},
                    'file': {'sha256': 'f' * 64},
                    'verification': {'passed': True},
                }
            )
        )
    return wt


def test_stack_c_records_the_source_hash_of_its_conversion(tmp_path: Path) -> None:
    pinned = _pinned(tmp_path)
    ok = models.record('c', _c_tree(tmp_path, pinned['scrfd_10g_bnkps']), 'none', pinned)
    assert ok['converted']['arcface_w600k_r50_uint8']['file_sha256'] == 'f' * 64
    assert ok['source_matches_pinned']['scrfd_10g_bnkps_uint8'] is True
    assert ok['source_matches_pinned']['arcface_w600k_r50_uint8'] is False


def test_check_refuses_a_c_conversion_that_did_not_verify(tmp_path: Path) -> None:
    pinned = _pinned(tmp_path)
    wt = _c_tree(tmp_path, pinned['scrfd_10g_bnkps'])
    for f in wt.rglob('model.json'):
        f.write_text(
            json.dumps(
                {
                    'source': {'sha256': 'a' * 64},
                    'file': {'sha256': 'f' * 64},
                    'verification': {'passed': False},
                }
            )
        )
    problems = models.check([models.record('c', wt, 'none', pinned)])
    assert problems == [f'stack c: the converter did not verify {list(models.PLAN_SOURCES)}']


def test_check_names_the_c_models_whose_source_is_not_the_pinned_onnx(tmp_path: Path) -> None:
    pinned = _pinned(tmp_path)
    doc = models.record('c', _c_tree(tmp_path, 'e' * 64), 'none', pinned)
    problems = models.check([doc])
    assert len(problems) == 1
    assert 'stack c' in problems[0]


def test_check_refuses_manifests_made_against_different_sets(tmp_path: Path) -> None:
    pinned = _pinned(tmp_path)
    a = models.record('a', _tree(tmp_path, 'a'), '10', pinned)
    b: dict[str, Any] = {
        **models.record('b', _tree(tmp_path, 'b'), '10', pinned),
        'pinned_onnx': {**pinned, 'scrfd_10g_bnkps': 'x'},
    }
    assert any('different ONNX sets' in p for p in models.check([a, b]))


def test_main_record_then_check_round_trip(tmp_path: Path) -> None:
    d = _set(tmp_path)
    wt = _tree(tmp_path, 'a')
    out = tmp_path / 'm.json'
    assert (
        models.main(
            [
                'record',
                '--stack',
                'a',
                '--worktree',
                str(wt),
                '--onnx-dir',
                str(d),
                '--trt-version',
                '10',
                '--out',
                str(out),
            ]
        )
        == 0
    )
    assert models.main(['check', str(out)]) == 0
