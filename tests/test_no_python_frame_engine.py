"""The Python frame engine is gone: one image engine, the Rust build in ``native/frame_engine/``.

The guard keeps its paths, its imports, its launch command, its requirements file, the old name of
the native image's folder and its one retired setting out of the tracked tree (plan 17, N3).
Records may name them: ``CHANGELOG.md`` and ``docs/design/`` (plans are records; the docs checker
still resolves their links), and so may the N0 test bed ``docker/frame-engine/compose.n0.yml``, whose
Python arm runs the saved image of the Python return point (never a build of this tree). The files below are held by other lanes of chapter 1, each with the
lane that removes the entry:

- ``docker/test/compose.yml`` and ``docker/test/compose.built.yml``: lane C1;
- ``docker/test/fake_frame_engine.py`` and ``tests/compose/test_fake_frame_engine.py``: lane C2;
- ``docs-site/docs/developer-guide/native-engine-comparison.md``: lane A2.

Text that only names the old directory in prose (a docstring, a docs page) is not matched here:
lane A2 rewrites those mentions.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

_ALLOWED_RECORDS = ('CHANGELOG.md', 'docs/design/', 'docker/frame-engine/compose.n0.yml')
_HELD_BY_OTHER_LANES = (
    'docker/test/compose.yml',  # lane C1
    'docker/test/compose.built.yml',  # lane C1
    'docker/test/fake_frame_engine.py',  # lane C2
    'tests/compose/test_fake_frame_engine.py',  # lane C2
    'docs-site/docs/developer-guide/native-engine-comparison.md',  # lane A2
)
#: Files that must name the retired setting: the retired lists, the native engine that refuses it
#: and the two tests that pin that refusal.
_RETIRED_SETTING = 'OP_FRAME_ENGINE_SWITCH_INTERVAL_MS'
_RETIRED_SETTING_HOMES = (
    'src/config/retired_env.py',
    'scripts/lib/retired_env.sh',
    'contracts/json/retired_env.json',
    'native/',
    'tests/native/test_native_process.py',
    'tests/compose/test_n0_bed.py',
    'tests/test_env_surface.py',  # the scan that leaves a refused name out of the settings
    'tests/parity/ledger/',  # the rows of the deleted Python tests of the setting
    'docs-site/',  # lane A2
)

_PYTHON_ENGINE_DIRS = ('frame_engine', 'tests/frame_engine_tests')

#: Regexes (git grep -E) for what only the Python engine had.
_PATTERNS = {
    'an import of the Python engine': (
        r'^[[:space:]]*(from|import)[[:space:]]+frame_engine([[:space:].]|$)'
    ),
    'the Python engine launch command': r'-m[[:space:]]+frame_engine([^[:alnum:]_]|$)',
    'the Python engine requirements file': r'frame-engine/requirements\.txt',
    'the old folder of the native image': r'docker/frame-engine-native',
}


def _git_grep(pattern: str, *, allowed: tuple[str, ...]) -> list[str]:
    exclude = [f':(exclude){p}' for p in (*allowed, 'tests/test_no_python_frame_engine.py')]
    done = subprocess.run(
        ['git', 'grep', '-n', '-I', '-E', '-e', pattern, '--', '.', *exclude],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    return done.stdout.splitlines()


def test_the_python_engine_directories_are_not_tracked() -> None:
    done = subprocess.run(
        ['git', 'ls-files', '--', *_PYTHON_ENGINE_DIRS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert done.stdout.split() == []


@pytest.mark.parametrize('what', sorted(_PATTERNS))
def test_nothing_names_the_python_engine(what: str) -> None:
    hits = _git_grep(_PATTERNS[what], allowed=(*_ALLOWED_RECORDS, *_HELD_BY_OTHER_LANES))
    assert hits == [], (
        f'{what} outside the records and the files held by other lanes:\n' + '\n'.join(hits)
    )


def test_the_retired_setting_is_named_only_where_it_is_refused_or_listed() -> None:
    hits = _git_grep(
        _RETIRED_SETTING,
        allowed=(*_ALLOWED_RECORDS, *_RETIRED_SETTING_HOMES),
    )
    assert hits == [], '\n'.join(hits)


def test_the_retired_setting_is_listed_as_retired() -> None:
    from src.config.retired_env import RETIRED_ENV

    assert _RETIRED_SETTING in RETIRED_ENV
    assert _RETIRED_SETTING in (ROOT / 'scripts/lib/retired_env.sh').read_text()
