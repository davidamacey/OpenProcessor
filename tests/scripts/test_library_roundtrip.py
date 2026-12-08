"""Offline tests of the sidecar round trip (gate row 4): the staging of the import folder and the
comparison of library A with the fresh library B that imported it.

No API runs: the served dumps are canned and the folders are temporary.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    library_metadata_parity as par,
    library_roundtrip as rt,
    library_source_manifest as man,
)


if TYPE_CHECKING:
    from pathlib import Path

EFFECTIVE: dict[str, Any] = {
    'taken_local': '2020-01-02T03:04:05',
    'offset_minutes': 120,
    'location': {'latitude': 48.123456789, 'longitude': -122.987654321},
    'title': 'Sunset',
    'caption': 'c',
    'keywords': ['Pier', 'Places/Coast'],
}


def _dump(count: int, **over: Any) -> dict[str, Any]:
    return {
        f'd/p{i}.jpg': {
            'read': {'time_source': 'exif_original'},
            'effective': {**EFFECTIVE, **over},
        }
        for i in range(count)
    }


def test_a_coordinate_at_the_sidecars_eight_decimals_is_the_same_place() -> None:
    near = {'location': {'latitude': 48.12345679, 'longitude': -122.98765432}}
    assert par.score_roundtrip(_dump(2), _dump(2, **near))['failed'] == 0
    far = {'location': {'latitude': 48.1235, 'longitude': -122.98765432}}
    failure = par.score_roundtrip(_dump(1), _dump(1, **far))['failures']
    assert failure == [{'file': 'd/p0.jpg', 'fields': ['lat']}]


def test_a_value_library_b_read_from_a_sidecar_fails_even_when_it_is_equal() -> None:
    after = _dump(1)
    after['d/p0.jpg']['read'] = {'time_source': 'sidecar'}
    assert par.score_roundtrip(_dump(1), after)['failures'] == [
        {'file': 'd/p0.jpg', 'fields': ['read_from_sidecar']}
    ]


def test_a_photo_library_b_does_not_hold_is_a_failure_and_keywords_compare_as_sets() -> None:
    after = _dump(1, keywords=['Places/Coast', 'Pier'])
    assert par.score_roundtrip(_dump(1), after)['failed'] == 0
    assert par.score_roundtrip(_dump(2), after)['failures'][0]['file'] == 'd/p1.jpg'


def test_the_api_form_compares_a_with_b_and_refuses_files_a_does_not_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served = {'A': _dump(3), 'B': _dump(3)}

    class _Fake:
        def __init__(self, project: str) -> None:
            self.project = project

        def photos(self) -> dict[str, Any]:
            return served[self.project]

    monkeypatch.setattr(
        par.ApiSource,
        'connect',
        lambda base, project, local, hosts, root, headers=None: _Fake(project),
    )
    files = tmp_path / 'files.json'
    files.write_text(json.dumps({f'd/p{i}.jpg': f'id{i}' for i in range(3)}))
    args = par.build_parser().parse_args(
        ['roundtrip', '--api-base', 'http://x', '--allow-insecure-http', '--project', 'A', '--root', str(tmp_path),
         '--files', str(files), '--after-project', 'B', '--after-root', str(tmp_path),
         '--source-root', str(tmp_path)]
    )  # fmt: skip
    before, after = par.roundtrip_served(args)
    assert sorted(before) == sorted(after) == [f'd/p{i}.jpg' for i in range(3)]
    files.write_text(json.dumps({'d/missing.jpg': 'idx'}))
    with pytest.raises(par.ParityError, match='does not serve 1 files'):
        par.roundtrip_served(args)


def test_a_change_under_the_source_root_fails_the_round_trip(tmp_path: Path) -> None:
    root = tmp_path / 'src'
    root.mkdir()
    (root / 'a.jpg').write_bytes(b'one')
    before = tmp_path / 'before.json'
    assert man.main(['snapshot', str(root), str(before)]) == 0
    args = par.build_parser().parse_args(
        ['roundtrip', '--root', str(root), '--manifest-before', str(before)]
    )
    assert par.source_changes(args) == []
    (root / 'a.jpg.xmp').write_bytes(b'sidecar written beside the original')
    assert par.source_changes(args) == ['added a.jpg.xmp']


def _stage_args(tmp_path: Path, files: dict[str, str]) -> tuple[Any, Path]:
    root, sidecars = tmp_path / 'src', tmp_path / 'sidecars'
    for rel in files:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b'img ' + rel.encode())
        (sidecars / f'{rel}.xmp').parent.mkdir(parents=True, exist_ok=True)
        (sidecars / f'{rel}.xmp').write_bytes(b'<xmp/>')
    listing = tmp_path / 'files.json'
    listing.write_text(json.dumps(files))
    out = tmp_path / 'import'
    args = rt.build_parser().parse_args(
        ['stage', '--files', str(listing), '--root', str(root), '--sidecars', str(sidecars),
         '--out', str(out)]
    )  # fmt: skip
    return args, out


def test_stage_copies_each_photo_with_its_sidecar_beside_it_and_leaves_the_source(
    tmp_path: Path,
) -> None:
    args, out = _stage_args(tmp_path, {'d/a.jpg': 'i1', 'b.jpg': 'i2'})
    before = man.snapshot(tmp_path / 'src')
    assert rt.stage_folder(args) == 0
    assert (out / 'd' / 'a.jpg').read_bytes() == b'img d/a.jpg'
    assert (out / 'd' / 'a.jpg.xmp').read_bytes() == b'<xmp/>'
    assert (out / 'b.jpg.xmp').is_file()
    assert man.diff(before, man.snapshot(tmp_path / 'src')) == []


def test_stage_refuses_a_target_inside_the_source_or_not_empty_or_a_missing_sidecar(
    tmp_path: Path,
) -> None:
    args, out = _stage_args(tmp_path, {'a.jpg': 'i1'})
    out.mkdir()
    (out / 'old').write_bytes(b'x')
    with pytest.raises(rt.RoundtripError, match='not empty'):
        rt.stage_folder(args)
    args.out = tmp_path / 'src' / 'inside'
    with pytest.raises(rt.RoundtripError, match='sources are never written'):
        rt.stage_folder(args)
    (tmp_path / 'sidecars' / 'a.jpg.xmp').unlink()
    args.out = tmp_path / 'fresh'
    with pytest.raises(rt.RoundtripError, match='no exported sidecar'):
        rt.stage_folder(args)
