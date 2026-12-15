"""An install recorded as 0.6.x cannot move to 0.7.0 or later in place: the installer says so
before it pulls, backs up or stops anything. Other runs never reach the refusal."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import test_cli_project
from installer_harness import PROJECT
from test_ownership_and_rerun import install


if TYPE_CHECKING:
    from installer_harness import Shimmed
    from installer_snapshots import Restore

inst = test_cli_project.inst

SENTENCE = 'this version cannot upgrade in place; export your datasets and import them'


def _pretend_060(shimmed: Shimmed) -> None:
    state = shimmed.root / 'inst' / '.install' / 'state.json'
    state.write_text(re.sub(r'"version": "[^"]*"', '"version": "v0.6.0"', state.read_text()))


def _installed_as_060(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    _pretend_060(shimmed)
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)


def test_a_060_install_asked_for_a_later_release_is_refused_before_anything_changes(
    shimmed: Shimmed,
) -> None:
    _installed_as_060(shimmed)
    result = install(shimmed)
    assert result.returncode != 0
    assert SENTENCE in result.stdout + result.stderr
    assert shimmed.mutating_docker_calls() == []
    assert not list((shimmed.root / 'inst' / '.install').glob('backup*'))


def test_a_move_between_two_060_versions_is_not_refused(shimmed: Shimmed) -> None:
    _installed_as_060(shimmed)
    result = shimmed.run(
        ['--unattended', '--dir', 'inst', '--project', PROJECT, '--version', 'v0.6.5']
    )
    assert SENTENCE not in result.stdout + result.stderr


def test_a_same_version_rerun_is_not_refused(shimmed: Shimmed, restore: Restore) -> None:
    restore('installed', shimmed)
    result = install(shimmed)
    assert result.returncode == 0
    assert SENTENCE not in result.stdout + result.stderr


def test_a_fresh_install_is_not_refused(shimmed: Shimmed) -> None:
    result = install(shimmed)
    assert result.returncode == 0
    assert SENTENCE not in result.stdout + result.stderr
