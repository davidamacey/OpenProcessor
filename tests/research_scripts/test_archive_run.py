"""Tests for scripts/research/archive_run.py, on tmp_path fixtures only."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from scripts.research import archive_run


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def mounted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(archive_run, 'is_mount', lambda _p: True)


def _run(tmp_path: Path) -> Path:
    run = tmp_path / 'src' / 'r9_demo'
    (run / 'sub').mkdir(parents=True)
    (run / 'a.json').write_text('{"x": 1}')
    (run / 'sub' / 'b.txt').write_text('hello')
    return run


def _roots(tmp_path: Path, public: Path, private: Path) -> Path:
    f = tmp_path / 'ARCHIVE_ROOTS.toml'
    f.write_text(f'public = "{public}"\nprivate = "{private}"\n')
    return f


def _go(tmp_path: Path, cls: str, dest: Path, public: Path, private: Path, *extra: str) -> int:
    run = tmp_path / 'src' / 'r9_demo'
    if not run.exists():
        _run(tmp_path)
    roots = _roots(tmp_path, public, private)
    return archive_run.main(
        [str(run), '--class', cls, '--dest', str(dest), '--roots-file', str(roots), *extra]
    )


def test_private_into_public_root_refused(tmp_path, mounted):
    pub, priv = tmp_path / 'pub', tmp_path / 'priv'
    inside = pub / 'deeper'
    inside.mkdir(parents=True)
    assert _go(tmp_path, 'private', inside, pub, priv) == 2
    assert not (inside / 'r9_demo').exists()


def test_private_dest_containing_public_root_refused(tmp_path, mounted):
    outer = tmp_path / 'outer'
    pub = outer / 'pub'
    pub.mkdir(parents=True)
    assert _go(tmp_path, 'private', outer, pub, tmp_path / 'priv') == 2
    assert not (outer / 'r9_demo').exists()


def test_private_equal_roots_refused(tmp_path, mounted):
    pub = tmp_path / 'pub'
    pub.mkdir()
    assert _go(tmp_path, 'private', pub, pub, tmp_path / 'priv') == 2


def test_symlinked_alias_of_public_root_refused(tmp_path, mounted):
    pub = tmp_path / 'pub'
    pub.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(pub)
    assert _go(tmp_path, 'private', alias, pub, tmp_path / 'priv') == 2


def test_non_mount_destination_refused(tmp_path):
    dest = tmp_path / 'priv'
    dest.mkdir()
    assert _go(tmp_path, 'private', dest, tmp_path / 'pub', dest) == 2
    assert _go(tmp_path, 'public', dest, dest, tmp_path / 'priv2') == 2
    assert not (dest / 'r9_demo').exists()


def test_private_with_missing_roots_file_refused(tmp_path, mounted):
    run = _run(tmp_path)
    dest = tmp_path / 'priv'
    dest.mkdir()
    rc = archive_run.main(
        [
            str(run),
            '--class',
            'private',
            '--dest',
            str(dest),
            '--roots-file',
            str(tmp_path / 'none.toml'),
        ]
    )
    assert rc == 2


def test_symlink_in_run_refused(tmp_path, mounted):
    run = _run(tmp_path)
    (run / 'link').symlink_to(run / 'a.json')
    dest = tmp_path / 'pub'
    dest.mkdir()
    assert _go(tmp_path, 'public', dest, dest, tmp_path / 'priv') == 2
    assert not (dest / 'r9_demo').exists()


def test_manifest_round_trip(tmp_path, mounted):
    run = _run(tmp_path)
    pub, priv = tmp_path / 'pub', tmp_path / 'priv'
    pub.mkdir()
    assert _go(tmp_path, 'public', pub, pub, priv) == 0
    copy = pub / 'r9_demo'
    manifest = json.loads((copy / 'MANIFEST.json').read_text())
    assert manifest['run_id'] == 'r9_demo'
    assert manifest['class'] == 'public'
    assert {'source_commit', 'date'} <= manifest.keys()
    files = {f['path']: f for f in manifest['files']}
    assert set(files) == {'a.json', 'sub/b.txt'}
    assert files['sub/b.txt']['size'] == 5
    assert files['sub/b.txt']['sha256'] == hashlib.sha256(b'hello').hexdigest()
    assert archive_run.verify_copy(copy) == []
    # source untouched (nothing deleted)
    assert (run / 'a.json').exists()
    (copy / 'sub' / 'b.txt').write_text('HELLO')
    assert archive_run.verify_copy(copy)


def test_existing_destination_run_refused(tmp_path, mounted):
    pub = tmp_path / 'pub'
    (pub / 'r9_demo').mkdir(parents=True)
    assert _go(tmp_path, 'public', pub, pub, tmp_path / 'priv') == 2


def test_dry_run_writes_nothing(tmp_path, mounted):
    pub = tmp_path / 'pub'
    pub.mkdir()
    assert _go(tmp_path, 'public', pub, pub, tmp_path / 'priv', '--dry-run') == 0
    assert not (pub / 'r9_demo').exists()
