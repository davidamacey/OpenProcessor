"""The print kit's preparation (``--prepare``): the plan, the planted photos, idempotence (lane EK12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.bench import (
    _print_eval_plant as plant,
    library_eval_memories as mem,
    library_eval_prints as kit,
)
from scripts.bench._eval_api import EXIT_PRECONDITION


# ------------------------------------------------------------------ the preparation


def _manifest(photos: int, series: int = 40) -> dict[str, Any]:
    return {
        'photos': [
            {
                'file': f'{i:06d}.jpg',
                'series': i % series,
                'kind': 'face',
                'identity': f'id{i % 3}',
                'excluded': False,
            }
            for i in range(photos)
        ],
    }


def _hires(tmp_path: Path, count: int = 8) -> Path:
    folder = tmp_path / 'hires_src'
    folder.mkdir(exist_ok=True)
    for i in range(count):
        (folder / f'{i}.jpg').write_bytes(b'jpeg %d' % i)
    return folder


def test_the_plan_fixes_the_album_year_and_birth_dates() -> None:
    plan = kit.plan_of(_manifest(900), seed=7)
    assert len(plan['album_files']) == 300 == len(set(plan['album_files']))
    assert plan['album_files'] == kit.plan_of(_manifest(900), seed=7)['album_files']
    assert plan['album_files'] != kit.plan_of(_manifest(900), seed=8)['album_files']
    assert plan['year'] in {2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026}
    assert len(plan['birth_dates']) == 5
    assert [2, 29] in [d[:2] for d in plan['birth_dates']]


def test_a_library_below_the_album_size_refuses_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        kit.plan_of(_manifest(299), seed=0)
    assert stop.value.code == EXIT_PRECONDITION
    assert '300' in capsys.readouterr().err


def test_prepare_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    times: list[str] = []
    monkeypatch.setattr(plant, 'write_exif_time', lambda path, taken: times.append(taken))

    def fake_prepare(argv: list[str]) -> int:
        calls.append(argv)
        library = Path(argv[argv.index('--work') + 1])
        library.mkdir(parents=True)
        (library / 'manifest.json').write_text(json.dumps(_manifest(400)))
        return 0

    monkeypatch.setattr(mem, 'main', fake_prepare)
    args = kit.build_parser().parse_args(
        ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
         '--fill-annotations', 'a', '--references', 'r.json', '--hires', str(_hires(tmp_path))]
    )  # fmt: skip
    assert kit.prepare(args) == 0
    assert calls[0][calls[0].index('--references') + 1] == 'r.json'
    first = (tmp_path / 'plan.json').read_text()
    assert kit.prepare(args) == 0
    assert len(calls) == 1
    assert (tmp_path / 'plan.json').read_text() == first


def test_prepare_without_references_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
            '--fill-annotations', 'a']  # fmt: skip
    with pytest.raises(SystemExit):
        kit.main(argv)
    assert (
        '--prepare needs --commons, --utility, --fill, --fill-annotations, --work, --references and --hires'
        in capsys.readouterr().err
    )


def test_prepare_passes_the_memories_kits_failure_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mem, 'main', lambda argv: 3)
    args = kit.build_parser().parse_args(
        ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
         '--fill-annotations', 'a', '--references', 'r.json', '--hires', str(_hires(tmp_path))]
    )  # fmt: skip
    assert kit.prepare(args) == 3
    assert not (tmp_path / 'plan.json').exists()


def test_prepare_adds_the_high_resolution_photos_to_the_library_and_the_album(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plant, 'write_exif_time', lambda path, taken: None)

    def fake_prepare(argv: list[str]) -> int:
        library = Path(argv[argv.index('--work') + 1])
        library.mkdir(parents=True)
        (library / 'manifest.json').write_text(json.dumps(_manifest(400)))
        return 0

    monkeypatch.setattr(mem, 'main', fake_prepare)
    args = kit.build_parser().parse_args(
        ['--prepare', '--work', str(tmp_path), '--commons', 'c', '--utility', 'u', '--fill', 'f',
         '--fill-annotations', 'a', '--references', 'r.json', '--hires', str(_hires(tmp_path))]
    )  # fmt: skip
    assert kit.prepare(args) == 0
    manifest = json.loads((tmp_path / 'library' / 'manifest.json').read_text())
    added = [p['file'] for p in manifest['photos'] if p['kind'] == 'hires']
    assert len(added) == 8
    assert all((tmp_path / 'library' / name).is_file() for name in added)
    album = json.loads((tmp_path / 'plan.json').read_text())['album_files']
    assert set(added) <= set(album)
    assert len(album) == 300 == len(set(album))
    assert kit.prepare(args) == 0
    assert len(json.loads((tmp_path / 'library' / 'manifest.json').read_text())['photos']) == 408


def test_too_few_high_resolution_photos_stop_the_preparation(tmp_path: Path) -> None:
    manifest = _manifest(400)
    with pytest.raises(SystemExit) as stop:
        plant.add_hires(manifest, tmp_path, _hires(tmp_path, count=5))
    assert stop.value.code == EXIT_PRECONDITION
    assert len(manifest['photos']) == 400


def test_a_person_with_twenty_photos_is_planted_in_the_largest_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times: dict[str, str] = {}
    monkeypatch.setattr(
        plant, 'write_exif_time', lambda path, taken: times.__setitem__(path.name, taken)
    )
    manifest = _manifest(400)
    for photo in manifest['photos'][:5]:  # series 0 becomes the largest
        photo['series'] = 0
    before = sum(p['series'] == 0 for p in manifest['photos'])
    identity = plant.plant_person(manifest, tmp_path)
    assert identity == 'id0'  # the identity with the most photos
    theirs = [p for p in manifest['photos'] if p['identity'] == identity]
    assert sum(p['series'] == 0 for p in theirs) >= 20
    moved = [p for p in theirs if p['file'] in times]
    assert sorted(times.values()) == [mem.taken(0, before + k) for k in range(len(moved))]
    assert all(p['series'] == 0 for p in moved)


def test_no_identity_with_twenty_photos_stops_the_preparation(tmp_path: Path) -> None:
    manifest = _manifest(40)  # three identities of about 13 photos
    with pytest.raises(SystemExit) as stop:
        plant.plant_person(manifest, tmp_path)
    assert stop.value.code == EXIT_PRECONDITION
