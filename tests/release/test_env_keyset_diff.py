"""scripts/release/env_keyset_diff.py: an upgraded install ends with the same setting names as a fresh one, or
a row of the allow file says why. Names only: a value is never printed."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.release.test_acceptance_run import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

SCRIPT = REPO_ROOT / 'scripts' / 'release' / 'env_keyset_diff.py'
SHIPPED_ALLOW = REPO_ROOT / 'scripts' / 'release' / 'env_keyset_allow.tsv'
SECRET = 'value-that-must-never-be-printed'


def _install(root: Path, env: str, managed: str | None = None) -> Path:
    (root / '.install').mkdir(parents=True)
    (root / '.env').write_text(env)
    if managed is not None:
        (root / '.install' / 'managed.env').write_text(managed)
    return root


def _shaped(root: Path, footprint: str, layout: str, names: tuple[str, ...]) -> Path:
    """An install that records its shape in .install/state.json, holding these names."""
    _install(root, ''.join(f'{name}={SECRET}\n' for name in names))
    (root / '.install' / 'state.json').write_text(
        f'{{"footprint": "{footprint}", "layout": "{layout}"}}'
    )
    return root


# what both installs of the round hold, whatever their shape
BOTH = (
    'API_WORKERS', 'OP_FOOTPRINT', 'OP_LAYOUT', 'OP_PG_EFFECTIVE_CACHE_SIZE', 'OP_PG_MAINTENANCE_WORK_MEM',
    'OP_PG_MEM_LIMIT', 'OP_PG_SHARED_BUFFERS', 'OP_PG_WORK_MEM',
)  # fmt: skip
# the names the round's fresh install (home, small, --executor rust) had and its upgraded one (scale, standard)
# had not, and the one the other way round (release audit of 28 Dec 2026)
FRESH_ONLY = (
    'OP_DB_API_CONNECTIONS_TOTAL', 'OP_FRAME_ENGINE_EXECUTOR', 'OP_HOME_APP_MEM_LIMIT',
    'OP_HOME_BACKUP_MEM_LIMIT', 'OP_HOME_BULK_CONCURRENCY', 'OP_HOME_ENGINE_MEM_RESERVATION',
    'OP_HOME_FAST_CONCURRENCY', 'OP_HOME_MAX_MEMORY_PER_CHILD_KB', 'OP_MODEL_IDLE_UNLOAD_S',
    'OP_PG_MAX_CONNECTIONS', 'OP_STAGED_INGEST', 'OP_VALKEY_MAXMEMORY', 'OP_VALKEY_MEM_LIMIT',
)  # fmt: skip


def _diff(upgraded: Path, fresh: Path, allow: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), '--upgraded', str(upgraded), '--fresh', str(fresh),
         '--allow', str(allow)],
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip


def test_the_same_names_in_different_files_are_no_difference(tmp_path: Path) -> None:
    old = _install(
        tmp_path / 'up', f'OP_UID={SECRET}\nexport API_PORT=1\n# OP_GONE=x\n', 'OP_LAYOUT=home\n'
    )
    new = _install(tmp_path / 'new', 'API_PORT=2\n', f'OP_UID=1000\nOP_LAYOUT={SECRET}\n')
    done = _diff(old, new, SHIPPED_ALLOW)
    assert done.returncode == 0, done.stdout + done.stderr
    assert SECRET not in done.stdout + done.stderr


def test_every_unexplained_name_of_either_side_is_named(tmp_path: Path) -> None:
    old = _install(tmp_path / 'up', f'OP_JOB_DRAIN_S={SECRET}\nOP_STOP_GRACE_JOBS=75\n')
    new = _install(tmp_path / 'new', f'OP_NEW={SECRET}\nOP_MODEL_CACHE_DIR=/x\n', 'OP_OTHER=1\n')
    done = _diff(old, new, SHIPPED_ALLOW)
    assert done.returncode == 1, done.stdout + done.stderr
    assert done.stdout.splitlines() == [
        'upgraded only: OP_JOB_DRAIN_S',
        'fresh only: OP_NEW',
        'fresh only: OP_OTHER',
    ]
    assert SECRET not in done.stdout + done.stderr


def test_an_allow_row_explains_its_own_side_only(tmp_path: Path) -> None:
    old = _install(tmp_path / 'up', 'OP_MODEL_CACHE_DIR=/x\n')
    new = _install(tmp_path / 'new', 'OP_STOP_GRACE_JOBS=75\n')
    done = _diff(old, new, SHIPPED_ALLOW)
    assert done.returncode == 1
    assert done.stdout.splitlines() == [
        'upgraded only: OP_MODEL_CACHE_DIR',
        'fresh only: OP_STOP_GRACE_JOBS',
    ]


def test_the_names_only_one_shape_writes_need_no_row(tmp_path: Path) -> None:
    old = _shaped(tmp_path / 'up', 'standard', 'scale', (*BOTH, 'OP_MODEL_PRELOAD'))
    new = _shaped(tmp_path / 'new', 'small', 'home', (*BOTH, *FRESH_ONLY))
    done = _diff(old, new, SHIPPED_ALLOW)
    assert done.returncode == 0, done.stdout + done.stderr
    assert SECRET not in done.stdout + done.stderr


@pytest.mark.parametrize(
    ('footprint', 'layout', 'lost'),
    [
        # written by the footprint table on both installs
        ('small', 'home', 'OP_HOME_APP_MEM_LIMIT'),
        # sized from the host on standard, from the table on small: written on both
        ('standard', 'scale', 'OP_PG_SHARED_BUFFERS'),
    ],
)
def test_a_name_the_upgrade_lost_still_fails(
    tmp_path: Path, footprint: str, layout: str, lost: str
) -> None:
    fresh_names = (*BOTH, *FRESH_ONLY)
    kept = tuple(n for n in (fresh_names if footprint == 'small' else BOTH) if n != lost)
    old = _shaped(tmp_path / 'up', footprint, layout, kept)
    new = _shaped(tmp_path / 'new', 'small', 'home', fresh_names)
    done = _diff(old, new, SHIPPED_ALLOW)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f'fresh only: {lost}' in done.stdout.splitlines()


def test_an_install_without_a_recorded_shape_explains_nothing(tmp_path: Path) -> None:
    old = _install(tmp_path / 'up', 'A=1\n')
    new = _install(tmp_path / 'new', 'A=1\nOP_HOME_APP_MEM_LIMIT=1\n')
    done = _diff(old, new, SHIPPED_ALLOW)
    assert done.returncode == 1
    assert done.stdout.splitlines() == ['fresh only: OP_HOME_APP_MEM_LIMIT']


def test_a_row_without_a_reason_or_a_missing_install_is_refused(tmp_path: Path) -> None:
    old = _install(tmp_path / 'up', 'A=1\n')
    new = _install(tmp_path / 'new', 'A=1\n')
    allow = tmp_path / 'allow.tsv'
    allow.write_text('OP_X\tfresh\t\n')
    refused = _diff(old, new, allow)
    assert refused.returncode == 2
    assert 'NAME<TAB>upgraded|fresh<TAB>REASON' in refused.stderr
    missing = _diff(tmp_path / 'nowhere', new, SHIPPED_ALLOW)
    assert missing.returncode == 2
    assert 'not an install directory' in missing.stderr


def test_the_shipped_allow_file_holds_the_harness_and_person_rows() -> None:
    rows = [
        ln.split('\t') for ln in SHIPPED_ALLOW.read_text().splitlines() if not ln.startswith('#')
    ]
    assert [(r[0], r[1]) for r in rows] == [
        ('OP_STOP_GRACE_JOBS', 'upgraded'),
        ('OP_MODEL_CACHE_DIR', 'fresh'),
        ('OP_MODEL_STORE_DIR', 'fresh'),
        ('OP_SOURCE_EXTRA_ROOTS', 'fresh'),
        ('OP_FRAME_ENGINE_EXECUTOR', 'fresh'),
        ('OP_MODEL_PRELOAD', 'upgraded'),
    ]
