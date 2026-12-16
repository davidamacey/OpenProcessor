"""Offline tests of scripts/datasets/fetch_format_set.py: licence refusal, the scene rule, the seeded RAW pick,
the survey paths from ``preview_serves`` and the ``encode`` / ``--list-only`` outputs (nothing is downloaded)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.datasets import fetch_format_set as ffs
from scripts.datasets._common import FetchError
from src.domain.raw_formats import preview_serves


if TYPE_CHECKING:
    from pathlib import Path


def _manifest() -> dict[str, Any]:
    return json.loads(ffs.MANIFEST.read_text(encoding='utf-8'))


def test_a_row_without_a_licence_is_refused() -> None:
    with pytest.raises(FetchError, match='without a licence'):
        ffs.check_licence({'path': 'a', 'licence': '', 'licence_url': 'https://x'})
    with pytest.raises(FetchError, match='without a licence'):
        ffs.check_licence({'path': 'a', 'licence': 'CC0-1.0', 'licence_url': ''})


def test_a_noncommercial_licence_is_refused_and_cc0_passes() -> None:
    row = {'path': 'a', 'licence': 'CC-BY-NC-SA-4.0', 'licence_url': 'https://x'}
    with pytest.raises(FetchError, match='allow list'):
        ffs.check_licence(row)
    ffs.check_licence({**row, 'licence': 'CC0-1.0'})


def _ann(image_id: int, w: float, h: float, cat: int = 1, crowd: int = 0) -> dict[str, Any]:
    return {'image_id': image_id, 'bbox': [0, 0, w, h], 'category_id': cat, 'iscrowd': crowd}


def test_the_scene_rule_picks_the_lowest_id_that_meets_both_parts() -> None:
    instances = {
        'images': [{'id': i, 'license': 4, 'coco_url': f'u{i}'} for i in (1, 2, 3, 4, 5)],
        'annotations': [
            _ann(1, 40, 40),  # one person only
            _ann(2, 40, 40),
            _ann(2, 10, 10),  # second box under 32 x 32
            _ann(3, 40, 40),
            _ann(3, 40, 40),  # no legible text
            _ann(4, 40, 40),
            _ann(4, 50, 50),  # meets both
            _ann(5, 40, 40),
            _ann(5, 50, 50),
        ],
    }
    text = {
        'anns': {'1': {'legibility': 'legible'}, '2': {'legibility': 'illegible'}},
        'imgToAnns': {'1': [1], '2': [2], '3': [2], '4': [1], '5': [1]},
    }
    pool = {1, 2, 3, 4, 5}
    assert ffs.pick_scene(instances, text, pool)['id'] == 4
    assert ffs.pick_scene(instances, text, pool)['licence'] == 'CC-BY-2.0'
    assert ffs.pick_scene(instances, text, {5, 4})['id'] == 4
    with pytest.raises(FetchError, match='scene rule'):
        ffs.pick_scene(instances, text, {1, 2, 3})


def _decoded() -> list[dict[str, Any]]:
    rows = [
        {
            'path': f'raw.pixls.us/{i}__{ext}.{ext}',
            'ext': ext,
            'ok': True,
            'flip': 0,
            'colors': 3,
            'licence': 'CC0-1.0',
        }
        for ext in ffs.RAW_EXTENSIONS
        for i in range(6)
    ]
    rows.append(
        {
            'path': 'raw.pixls.us/9__nc.dng',
            'ext': 'dng',
            'ok': True,
            'flip': 6,
            'colors': 3,
            'licence': 'CC-BY-NC-SA-4.0',
        }
    )
    rows.append(
        {
            'path': 'raw.pixls.us/8__bad.cr2',
            'ext': 'cr2',
            'ok': False,
            'flip': 6,
            'colors': 3,
            'licence': 'CC0-1.0',
        }
    )
    rows.append(
        {
            'path': 'raw.pixls.us/7__lin.dng',
            'ext': 'dng',
            'ok': True,
            'flip': 5,
            'colors': 1,
            'licence': 'CC0-1.0',
        }
    )
    return rows


def test_the_raw_pick_is_stable_for_the_seed_and_follows_the_rules() -> None:
    first = ffs.pick_raw(_decoded())
    assert first == ffs.pick_raw(list(reversed(_decoded())))
    assert first != ffs.pick_raw(_decoded(), seed=1)
    per_ext = {e: sum(r['ext'] == e for r in first) for e in ffs.RAW_EXTENSIONS}
    assert all(1 <= n <= ffs.RAW_PER_EXTENSION + 1 for n in per_ext.values())
    assert all(r['ok'] and r['licence'] == 'CC0-1.0' for r in first)
    assert any(r['flip'] in ffs.RAW_FLIPS for r in first)
    assert any(r['colors'] != 3 for r in first)


def test_the_survey_has_26_files_each_with_the_path_preview_serves_gives() -> None:
    manifest = _manifest()
    survey = manifest['raw_survey']
    assert len(survey) == 26
    for item in survey:
        path, reason = ffs.survey_path(item)
        if item['preview'] is None:
            assert (path, reason) == ('full', 'no_embedded_jpeg')
            continue
        want = preview_serves(tuple(item['preview']), tuple(item['full']), ())
        assert (path, reason) == (('preview', 'served') if want is None else ('full', want))
    rows = ffs.survey_rows(manifest)
    by_name = {r['path'].rsplit('/', 1)[1]: r for r in rows}
    assert by_name['3-2.RW2']['expect_reason'] == 'preview_small'
    assert by_name['IQ4_150MP_L_14.iiq']['expect_path'] == 'full'
    assert by_name['RAW.CR3']['expect_reason'] == 'no_embedded_jpeg'
    assert by_name['B13A0729.CR2']['expect_path'] == 'preview'
    assert all(r['licence'] == 'CC0-1.0' and r['licence_url'] for r in rows)


def test_encode_prints_the_container_argv_and_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError('encode must not run a process')

    monkeypatch.setattr('subprocess.run', boom)
    monkeypatch.setattr('subprocess.Popen', boom)
    assert ffs.main(['encode', '--out', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith('docker run --rm -v ')
    assert 'debian:trixie-slim@sha256:' in out
    for tool in ('jpegtran', 'cwebp', 'heif-enc', 'avifenc', 'cjxl', 'opj_compress'):
        assert tool in out


def test_list_only_prints_the_plan_without_the_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ffs.main(['fetch', '--out', str(tmp_path), '--list-only']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['seed'] == ffs.SEED
    assert len(plan['files']) == 26
    assert not list(tmp_path.iterdir())
