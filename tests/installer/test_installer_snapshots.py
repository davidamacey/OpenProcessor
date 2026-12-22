"""A restored installer snapshot is the state a fresh run of its recipe leaves, and nothing else.

Every test that starts from a snapshot trusts this: the install it gets equals the one it would have made.
Two fresh installs differ in a few things by nature (the times, the seconds a step took, random secrets,
``mktemp`` names, the time stamp in a backup's folder name); ``VOLATILE`` names each, and everything else
is compared file by file: type, owner, mode and content. File times are not compared.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from typing import TYPE_CHECKING

import pytest
from installer_harness import Shimmed
from installer_snapshots import BUILDS, PARTS, frozen_snapshot, thaw


if TYPE_CHECKING:
    from pathlib import Path

    from installer_snapshots import Restore

KEYS = sorted(BUILDS)
# Compared by name and mode only: the installer does not make them, `add_release` does, and a gzip
# header carries the time it was written.
NAME_ONLY = ('rel/',)
# (pattern, replacement) applied to the names and to the content of every file, after the root is masked.
VOLATILE = (
    (re.compile(rb'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z?'), b'@TIME@'),
    # a row of the summary's step timings table
    (re.compile(rb' +\d+\.\ds  (?=(?:ok|failed)  )'), b' @N@s  '),
    # the name of a run's step timings file
    (re.compile(rb'timings-\d{8}T\d{6}\.\d{6}Z'), b'timings-@STAMP@'),
    (re.compile(rb'\d{8}T?\d{6}Z?'), b'@STAMP@'),
    (re.compile(rb'"seconds": \d+'), b'"seconds": @N@'),
    # a certificate made for this install
    (re.compile(rb'OP_TLS_PIN_SHA256=\S+'), b'OP_TLS_PIN_SHA256=@PIN@'),
    (re.compile(rb'/tmp/tmp\.[A-Za-z0-9]{10}'), b'/tmp/@MKTEMP@'),
)
# Random per install: a password, a key. Compared by length.
SECRET_FOLDERS = ('inst/secrets/',)
# Made by the install of its own, key pairs included: compared by their first line (the PEM header).
PEM = ('.pem',)
# Steps that run side by side write their lines in the order they finish.
LINES_IN_ANY_ORDER = ('.install/install.log',)
# One line per step, `name<TAB>status<TAB>seconds`.
STEP_SECONDS = ('.install/groups.tsv',)
# `step<TAB>start<TAB>seconds<TAB>result`, one file per run.
TIMINGS = 'inst/.install/timings-'


def _mask(data: bytes, root: Path) -> bytes:
    for name in {str(root), str(root.resolve())}:
        data = data.replace(name.encode(), b'@ROOT@')
    for pattern, now in VOLATILE:
        data = pattern.sub(now, data)
    return data


def _tree(root: Path) -> dict[str, tuple]:
    entries: dict[str, tuple] = {}
    paths = [root / part for part in PARTS] + [root / 'shim.log']
    for top in paths:
        if not top.exists():
            continue
        for path in [top, *sorted(top.rglob('*'))]:
            rel = _mask(str(path.relative_to(root)).encode(), root).decode()
            st = path.lstat()
            kind = 'link' if path.is_symlink() else 'dir' if path.is_dir() else 'file'
            body: object = None
            if kind == 'link':
                body = _mask(str(path.readlink()).encode(), root)
            elif kind == 'file' and not rel.startswith(NAME_ONLY):
                data = path.read_bytes()
                if rel.startswith(SECRET_FOLDERS):
                    body = data.splitlines()[0] if rel.endswith(PEM) else len(data)
                else:
                    if rel.endswith(STEP_SECONDS):
                        data = re.sub(rb'\t\d+(?=\n|$)', b'\t@N@', data)
                    if rel.startswith(TIMINGS):
                        data = re.sub(rb'\t\d+\.\d\t', b'\t@N@\t', data)
                    text = _mask(data, root)
                    if rel.endswith(LINES_IN_ANY_ORDER):
                        text = b'\n'.join(sorted(text.splitlines()))
                    body = hashlib.sha256(text).hexdigest()
            entries[rel] = (kind, st.st_uid, st.st_mode, body)
    return entries


def _explain(fresh: Path, restored: Path, paths: list[str]) -> str:
    """The first lines that differ in each file, so a red names what moved."""
    out = []
    for rel in paths:
        a, b = fresh / rel, restored / rel
        if a.is_file() and b.is_file():
            lines = difflib.unified_diff(
                _mask(a.read_bytes(), fresh).decode(errors='replace').splitlines(),
                _mask(b.read_bytes(), restored).decode(errors='replace').splitlines(),
                lineterm='',
                n=0,
            )
            out.append(f'{rel}: ' + ' | '.join(list(lines)[2:8]))
        else:
            out.append(rel)
    return '\n'.join(out)


def _release_in_root(host: Shimmed) -> Path:
    """Where the host reads its release from: relative to its root when it is inside it."""
    return (
        host.release.relative_to(host.root)
        if host.release.is_relative_to(host.root)
        else host.release
    )


def _fresh(key: str, root: Path, release: Path) -> Shimmed:
    built = Shimmed(root=root, release=release)
    BUILDS[key](built)
    return built


@pytest.mark.parametrize('key', KEYS)
def test_a_restored_snapshot_equals_a_fresh_install(
    key: str, tmp_path: Path, fake_release: Path, restore: Restore
) -> None:
    fresh = _fresh(key, tmp_path / 'fresh', fake_release)
    restored = Shimmed(root=tmp_path / 'restored', release=fake_release)
    restore(key, restored)
    want, got = _tree(fresh.root), _tree(restored.root)
    assert sorted(got) == sorted(want)
    differing = [p for p in want if got[p] != want[p]]
    assert not differing, _explain(fresh.root, restored.root, differing)
    assert _release_in_root(restored) == _release_in_root(fresh)


@pytest.mark.parametrize('key', KEYS)
def test_no_file_of_a_snapshot_names_the_directory_it_was_built_in(
    key: str, snapshot_store: Path, fake_release: Path
) -> None:
    frozen = frozen_snapshot(key, snapshot_store, fake_release)
    built_in = [
        str(frozen.parent / 'build').encode(),
        str((frozen.parent / 'build').resolve()).encode(),
    ]
    holding = [
        str(p.relative_to(frozen))
        for p in sorted(frozen.rglob('*'))
        if p.is_file() and not p.is_symlink() and any(n in p.read_bytes() for n in built_in)
    ]
    assert holding == []


def test_a_restored_copy_belongs_to_its_test(
    tmp_path: Path, fake_release: Path, restore: Restore
) -> None:
    first = Shimmed(root=tmp_path / 'one', release=fake_release)
    inst = restore('clean_core', first)
    (inst / '.env').write_text('CHANGED_BY_ONE=1\n')
    (first.state / 'one_was_here').write_text('x')
    second = Shimmed(root=tmp_path / 'two', release=fake_release)
    restore('clean_core', second)
    assert 'CHANGED_BY_ONE' not in (second.root / 'inst' / '.env').read_text()
    assert not (second.state / 'one_was_here').exists()


def test_an_unknown_recipe_is_named(tmp_path: Path, fake_release: Path, restore: Restore) -> None:
    with pytest.raises(KeyError, match='no snapshot recipe named'):
        restore('no_such_recipe', Shimmed(root=tmp_path / 'x', release=fake_release))


def test_thaw_writes_the_root_of_the_host_it_fills(
    tmp_path: Path, snapshot_store: Path, fake_release: Path
) -> None:
    host = Shimmed(root=tmp_path / 'host', release=fake_release)
    thaw(frozen_snapshot('clean_core', snapshot_store, fake_release), host)
    state = (host.root / 'inst' / '.install' / 'state.json').read_text()
    assert str((host.root / 'inst').resolve()) in state
    assert '@OP_SNAPSHOT_ROOT' not in state
