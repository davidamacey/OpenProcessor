"""The library-only install: `--tiers core,cropwright[,render]` runs no project service.

Owner ruling of 26 November: many people want only the photo library and may not have the VRAM
for a VLM, a trainer or a segmenter. Nothing the library needs lives in the `curation` profile
(docs/design chapter 6 card P4), so the installer's closure must not add it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import PROJECT, RELEASE, REPO_ROOT, SCRIPT


if TYPE_CHECKING:
    from installer_harness import Shimmed

GROUPS = REPO_ROOT / 'scripts' / 'lib' / 'model_groups.sh'


def _closure(bash, tiers: str) -> list[str]:
    done = bash(f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; tiers_close_dependencies "{tiers}"')
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


@pytest.mark.parametrize(
    ('tiers', 'closure'),
    [
        ('cropwright', ['core', 'cropwright']),
        ('core,cropwright', ['core', 'cropwright']),
        ('core,cropwright,render', ['core', 'cropwright', 'render']),
        ('render', ['core', 'render']),
        ('curation', ['core', 'curation']),
        ('vlm', ['core', 'curation', 'vlm']),
        ('segmenter', ['core', 'curation', 'segmenter']),
        ('trainer', ['core', 'curation', 'trainer']),
        ('cropwright,vlm', ['core', 'curation', 'vlm', 'cropwright']),
    ],
)
def test_the_closure_adds_curation_only_for_the_project_tiers(
    bash, tiers: str, closure: list[str]
) -> None:
    assert _closure(bash, tiers) == closure


def _profiles(shimmed: Shimmed) -> set[str]:
    return set(filter(None, env_file(shimmed)['COMPOSE_PROFILES'].split(',')))


def test_library_only_writes_no_project_profile(shimmed: Shimmed) -> None:
    done = configure(shimmed, tiers='core,cropwright,render')
    assert done.returncode == 0, done.stderr
    assert _profiles(shimmed) == {'cropwright', 'render', 'export'}


@pytest.mark.parametrize('footprint', ['tiny', 'small', 'standard'])
def test_every_footprint_of_a_core_install_gets_the_export_worker(
    shimmed: Shimmed, footprint: str
) -> None:
    """Owner decision 15 Dec 2026 (plan 22 PD-Q2 (b)): a library-only install on the smallest home footprint can
    still add its own detector, so `model-export-worker` (compose profile `export`) runs on every footprint."""
    done = configure(shimmed, '--footprint', footprint, tiers='core,cropwright,render')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'export' in _profiles(shimmed)


def test_the_plan_names_what_a_library_only_install_leaves_off(shimmed: Shimmed) -> None:
    done = dry(shimmed, tiers='core,cropwright,render')
    assert done.returncode == 0, done.stderr
    off = next(ln for ln in done.stdout.splitlines() if ln.startswith('  OFF  '))
    for item in (
        'curation (tier off)',
        'vlm (tier off)',
        'trainer (tier off)',
        'segmenter (tier off)',
    ):
        assert item in off


WIDE = 'core,curation,vlm,trainer,cropwright,render'
LIBRARY = 'core cropwright render'


def _install(shimmed: Shimmed, tiers: str | None):
    shimmed.flag('allow_mutations')
    args = [
        '--unattended',
        '--no-start',
        '--dir',
        'inst',
        '--project',
        PROJECT,
        '--version',
        RELEASE,
    ]
    if tiers is not None:
        args += ['--tiers', tiers]
    return shimmed.run(args, OP_HEALTH_TIMEOUT='1')


def test_adding_the_project_tiers_later_keeps_the_data_and_removes_nothing(
    shimmed: Shimmed,
) -> None:
    first = _install(shimmed, 'core,cropwright,render')
    assert first.returncode == 0, first.stderr[-1500:]
    assert _profiles(shimmed) == {'cropwright', 'render', 'export'}
    keep = shimmed.root / 'inst' / 'data' / 'library-marker'
    keep.write_text('a photo that must survive\n')
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)

    wider = _install(shimmed, WIDE)
    assert wider.returncode == 0, wider.stderr[-1500:]
    assert _profiles(shimmed) == {'curation', 'vlm', 'training', 'cropwright', 'render', 'export'}
    assert keep.read_text() == 'a photo that must survive\n'
    calls = shimmed.mutating_docker_calls()
    forbidden = (' down', ' rm ', 'volume rm', 'volume prune', ' system prune', ' stop')
    assert not [c for c in calls if any(f in f' {c} ' for f in forbidden)], calls


def test_a_rerun_without_tiers_keeps_the_library_only_tiers(shimmed: Shimmed) -> None:
    assert _install(shimmed, 'core,cropwright,render').returncode == 0
    again = _install(shimmed, None)
    assert again.returncode == 0, again.stderr[-1500:]
    assert _profiles(shimmed) == {'cropwright', 'render', 'export'}


def _groups(bash, tiers: str, encoder: str = '') -> list[str]:
    env = f'OP_CORE_ENCODER={encoder} ' if encoder else ''
    return bash(f'source "{GROUPS}"; {env}model_setup_groups_for_tiers "{tiers}"').stdout.split()


def test_the_project_tiers_add_no_model_group(bash) -> None:
    """Widening the tiers later installs no model: every group is the core tier's."""
    assert _groups(bash, 'core cropwright render') == _groups(bash, WIDE.replace(',', ' '))
    assert 'pe' in _groups(bash, LIBRARY)


def test_mobileclip_is_installed_in_a_library_only_install(bash) -> None:
    groups = _groups(bash, LIBRARY, 'mobileclip')
    assert 'mobileclip' in groups
    required = bash(
        f'source "{GROUPS}"; OP_CORE_ENCODER=mobileclip model_setup_required_models "{LIBRARY}"'
    ).stdout
    assert 'mobileclip2_s2_image_encoder' in required
    assert 'mobileclip2_s2_text_encoder' in required


def test_a_project_tier_still_brings_curation(shimmed: Shimmed) -> None:
    done = configure(shimmed, tiers='core,cropwright,vlm')
    assert done.returncode == 0, done.stderr
    assert _profiles(shimmed) == {'curation', 'vlm', 'cropwright', 'export'}
