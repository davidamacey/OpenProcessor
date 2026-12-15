"""The services a restore stops (scripts/lib/cli_backup.sh, ``_BACKUP_APP_SERVICES``) are real services.

The list is filtered by the active services of the install's file list, so one list serves both layouts: on home the
split names (``api-py``, ``jobs-beat``) are not active and the combined ``api`` is. A name no layout defines would
rot unseen, because the filter drops it silently; the home layout's old merged ``worker`` and ``worker-fast`` were
such names once `api` replaced them.
"""

from __future__ import annotations

import re

import yaml
from installer_harness import REPO_ROOT


def _listed() -> list[str]:
    text = (REPO_ROOT / 'scripts/lib/cli_backup.sh').read_text()
    body = re.search(r'^_BACKUP_APP_SERVICES=\(\n(.*?)^\)', text, re.M | re.S)
    assert body
    return body.group(1).split()


def _defined() -> set[str]:
    base = yaml.safe_load((REPO_ROOT / 'docker-compose.yml').read_text())['services']
    # the home overlay carries `!override` tags a safe loader cannot read: its service keys are two-space lines
    home = re.findall(
        r'^  ([a-z][a-z0-9-]*):\s*$',
        (REPO_ROOT / 'deploy/compose/docker-compose.home.yml').read_text(),
        re.M,
    )
    return set(base) | set(home)


def test_every_listed_service_is_defined_by_some_layout() -> None:
    assert set(_listed()) <= _defined()


def test_the_merged_home_workers_are_not_listed_any_more() -> None:
    assert not {'worker', 'worker-fast'} & set(_listed())
    assert not {'worker', 'worker-fast'} & _defined()


def test_the_combined_container_and_the_backup_runner_are_stopped_for_a_restore() -> None:
    assert {'api', 'backup-worker'} <= set(_listed())
