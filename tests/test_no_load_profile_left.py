"""``OP_LOAD_PROFILE`` and its two overlay files are gone: no tracked file may still use them.

``OP_MODEL_PRELOAD`` (the models the frame engine loads at start) and ``OP_MODEL_ON_DEMAND`` (load the
others on first use) replaced them (docs/design/deployment_profiles_plan.md, section 6.1). The
retired name stays where it is refused, and in history files that record what was true then.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
RETIRED = ('OP_LOAD_PROFILE', 'docker-compose.ingest-focus.yml', 'docker-compose.faces-off.yml')
#: Where the retired names may still be spelled: the refusals, their tests, and records of the past.
ALLOWED = (
    'src/config/retired_env.py',
    'scripts/lib/retired_env.sh',
    'tests/config/test_retired_env.py',
    'tests/installer/test_retired_load_profile.py',
    'tests/installer/test_env_upgrade.py',  # the upgrade test seeds an .env of the previous release
    'tests/test_no_load_profile_left.py',
    'contracts/json/retired_env.json',
    'docs-site/docs/operations/ingest-load-profile.mdx',
    'CHANGELOG.md',
    'frontend/CHANGELOG.md',
    'docs/design/',
    'docs/reviews/',
    'artifacts_local/',
    'tests/parity/',
    '.test_durations',
)


def _tracked() -> list[str]:
    done = subprocess.run(
        ['git', 'ls-files'],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return [f for f in done.stdout.splitlines() if not f.startswith(ALLOWED)]


@functools.cache
def _files_naming_a_retired_name() -> dict[str, list[str]]:
    """One pass over the tracked files for every retired name (the cases below share it)."""
    left: dict[str, list[str]] = {name: [] for name in RETIRED}
    for f in _tracked():
        if not (REPO_ROOT / f).is_file():
            continue
        content = (REPO_ROOT / f).read_text(errors='ignore')
        for name in RETIRED:
            if name in content:
                left[name].append(f)
    return left


@pytest.mark.parametrize('name', RETIRED)
def test_no_tracked_file_uses_a_retired_load_setting(name: str) -> None:
    left = _files_naming_a_retired_name()[name]
    assert left == [], f'{name} is retired; still named in {left}'
