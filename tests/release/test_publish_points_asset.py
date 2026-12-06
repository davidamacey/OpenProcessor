"""scripts/release/publish_points_asset.py: the points-of-interest file staged as a release asset set.

No network: a small fake maintainer build (data file, notice, manifest) is staged into a local folder with
checksums and the Overture licence note, and the fetcher's own manifest rules decide what is refused.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / 'scripts' / 'release' / 'publish_points_asset.py'
RELEASE = '2026-11-18.0'
DATA = f'points-{RELEASE}.csv.gz'


def _load():
    spec = importlib.util.spec_from_file_location('publish_points_asset', MODULE_PATH)
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules['publish_points_asset'] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pub():
    return _load()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(data: bytes, notice: bytes, **over: object) -> dict[str, object]:
    manifest: dict[str, object] = {
        'dataset_version': f'overture-{RELEASE}',
        'release': RELEASE,
        'source': 'Overture Maps Foundation',
        'theme': 'places',
        'licences': ['Apache-2.0', 'CC0-1.0', 'CDLA-Permissive-2.0'],
        'countries': None,
        'rows': 4_417_512,
        'data_file': DATA,
        'notice_file': 'NOTICE.txt',
        'files': {
            DATA: {'bytes': len(data), 'sha256': sha256(data)},
            'NOTICE.txt': {'bytes': len(notice), 'sha256': sha256(notice)},
        },
    }
    manifest.update(over)
    return manifest


def _build(root: Path, **over: object) -> Path:
    root.mkdir()
    data, notice = b'name,kind\nfake landmarks', b'Foursquare notice'
    (root / DATA).write_bytes(data)
    (root / 'NOTICE.txt').write_bytes(notice)
    (root / 'manifest.json').write_text(json.dumps(_manifest(data, notice, **over)))
    return root


def test_a_run_stages_the_files_with_checksums_and_the_licence_note(pub, tmp_path: Path) -> None:
    out = pub.publish(_build(tmp_path / 'src'), tmp_path / 'out')
    assert {p.name for p in out.iterdir()} == {
        DATA,
        'NOTICE.txt',
        f'points-{RELEASE}.manifest.json',
        'OVERTURE-LICENCE-NOTE.txt',
        'SHA256SUMS',
    }
    sums = dict(line.split('  ', 1)[::-1] for line in (out / 'SHA256SUMS').read_text().splitlines())
    assert set(sums) == {p.name for p in out.iterdir()} - {'SHA256SUMS'}
    assert all(sha256((out / n).read_bytes()) == d for n, d in sums.items())
    note = (out / 'OVERTURE-LICENCE-NOTE.txt').read_text()
    for needle in (
        'Overture Maps Foundation',
        'CDLA Permissive 2.0',
        'Apache License 2.0',
        'CC0 1.0',
    ):
        assert needle in note
    assert pub.verify(out) == []


def test_the_staged_manifest_is_the_one_the_fetcher_accepts(pub, tmp_path: Path) -> None:
    from src.domain import points_of_interest as poi

    out = pub.publish(_build(tmp_path / 'src'), tmp_path / 'out')
    manifest = poi.parse_manifest(json.loads((out / f'points-{RELEASE}.manifest.json').read_text()))
    assert (manifest.data_file, manifest.notice_file) == (DATA, 'NOTICE.txt')
    assert manifest.countries is None


@pytest.mark.parametrize(
    ('over', 'message'),
    [
        ({'licences': ['ODbL-1.0']}, 'ODbL-1.0'),
        ({'source': 'Somebody Else'}, 'not Overture'),
        ({'dataset_version': f'overture-{RELEASE}:FR', 'countries': ['FR']}, 'country subset'),
        ({'data_file': 'places.csv.gz'}, 'is not named'),
    ],
)
def test_a_manifest_the_app_would_refuse_is_refused_and_nothing_is_written(
    pub, tmp_path: Path, over: dict[str, object], message: str
) -> None:
    src = _build(tmp_path / 'src')
    manifest = json.loads((src / 'manifest.json').read_text())
    manifest.update(over)
    if 'data_file' in over:
        manifest['files'] = {
            over['data_file']: manifest['files'][DATA],
            'NOTICE.txt': manifest['files']['NOTICE.txt'],
        }
        (src / 'places.csv.gz').write_bytes((src / DATA).read_bytes())
    (src / 'manifest.json').write_text(json.dumps(manifest))
    out = tmp_path / 'out'
    with pytest.raises(pub.PublishError, match=message):
        pub.publish(src, out)
    assert not out.exists()


def test_a_file_that_differs_from_the_manifest_checksum_is_refused(pub, tmp_path: Path) -> None:
    src = _build(tmp_path / 'src')
    (src / DATA).write_bytes(b'tampered')
    with pytest.raises(pub.PublishError, match='SHA-256 differs'):
        pub.publish(src, tmp_path / 'out')


def test_a_missing_notice_is_refused(pub, tmp_path: Path) -> None:
    src = _build(tmp_path / 'src')
    (src / 'NOTICE.txt').unlink()
    with pytest.raises(pub.PublishError, match=r'NOTICE\.txt'):
        pub.publish(src, tmp_path / 'out')


def test_a_non_empty_output_folder_is_refused(pub, tmp_path: Path) -> None:
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'stale').write_bytes(b'x')
    with pytest.raises(pub.PublishError, match='not empty'):
        pub.publish(_build(tmp_path / 'src'), out)


def test_verify_names_a_tampered_and_an_unlisted_file(pub, tmp_path: Path) -> None:
    out = pub.publish(_build(tmp_path / 'src'), tmp_path / 'out')
    (out / DATA).write_bytes(b'tampered')
    (out / 'extra.txt').write_bytes(b'x')
    problems = pub.verify(out)
    assert any(DATA in p and 'SHA256SUMS' in p for p in problems)
    assert any(DATA in p and 'manifest' in p for p in problems)
    assert any('extra.txt' in p for p in problems)


def test_the_command_line_stages_and_verifies(
    pub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src, out = _build(tmp_path / 'src'), tmp_path / 'out'
    assert pub.main(['--source-dir', str(src), '--out', str(out)]) == 0
    assert 'nothing was uploaded' in capsys.readouterr().out
    assert pub.main(['--verify', str(out)]) == 0
    (out / 'NOTICE.txt').write_bytes(b'tampered')
    assert pub.main(['--verify', str(out)]) == 1
