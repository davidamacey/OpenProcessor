"""``scripts/dev/prune_test_durations.py`` drops the timings of deleted test files and nothing else."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'dev' / 'prune_test_durations.py'


def _run(tmp_path: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--durations',
            str(tmp_path / 'd.json'),
            '--root',
            str(tmp_path),
            *flags,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _tree(tmp_path: Path) -> dict[str, float]:
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 'test_kept.py').write_text('')
    durations = {
        'tests/test_kept.py::test_a': 1.5,
        'tests/test_kept.py::test_b[x-1]': 0.25,
        'tests/test_gone.py::test_a': 9.0,
        'tests/gone_dir/test_c.py::TestK::test_d': 2.0,
    }
    (tmp_path / 'd.json').write_text(json.dumps(durations, indent=4) + '\n')
    return durations


def test_ids_of_a_deleted_file_are_dropped_and_the_rest_keep_their_order_and_values(
    tmp_path: Path,
) -> None:
    _tree(tmp_path)
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    kept = json.loads((tmp_path / 'd.json').read_text())
    assert kept == {'tests/test_kept.py::test_a': 1.5, 'tests/test_kept.py::test_b[x-1]': 0.25}
    assert '2 of 4 ids' in done.stdout
    assert (tmp_path / 'd.json').read_text().startswith('{\n    "tests/test_kept.py')


def test_check_changes_nothing_and_fails_while_stale_ids_remain(tmp_path: Path) -> None:
    before = _tree(tmp_path)
    assert _run(tmp_path, '--check').returncode == 1
    assert json.loads((tmp_path / 'd.json').read_text()) == before
    assert _run(tmp_path).returncode == 0
    assert _run(tmp_path, '--check').returncode == 0
