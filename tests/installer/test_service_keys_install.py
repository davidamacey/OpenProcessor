"""The installer makes the API keys of the services that call the API (chapter 13), once the stack is
healthy: ``./openprocessor user service-keys`` is idempotent, keeps the key files at mode 600 and prints
only names. The workers read their file at start, so a key that was made or replaced restarts them."""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

from installer_harness import install
from test_lifecycle import index_of


if TYPE_CHECKING:
    from installer_harness import Shimmed

KEYS = 'api-py python -m scripts.admin.service_keys'
WORKERS = 'restart curation-detection-worker curation-vlm-worker'


def test_the_install_makes_the_service_keys_after_the_health_check(shimmed: Shimmed) -> None:
    result = install(shimmed, tiers='core,curation')
    assert result.returncode == 0, result.stderr[-3000:]
    m = shimmed.mutating_docker_calls()
    probes = index_of(m, ' exec -T api-py python -c')
    keys = index_of(m, KEYS)
    assert probes < keys < index_of(m, 'api-py python -m scripts.library.install_places')
    assert f'{shimmed.root}/inst/secrets/service_keys:/out' in m[keys]
    assert '--rotate' not in m[keys]


def test_the_key_files_are_private_to_the_installing_user(shimmed: Shimmed) -> None:
    assert install(shimmed, tiers='core,curation').returncode == 0
    folder = shimmed.root / 'inst' / 'secrets' / 'service_keys'
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for name in ('detection-worker', 'vlm-worker'):
        assert stat.S_IMODE((folder / name).stat().st_mode) == 0o600


def test_workers_restart_when_a_key_was_made(shimmed: Shimmed) -> None:
    shimmed.flag('service_keys_made')
    result = install(shimmed, tiers='core,curation')
    assert result.returncode == 0, result.stderr[-3000:]
    m = shimmed.mutating_docker_calls()
    assert index_of(m, KEYS) < index_of(m, WORKERS)


def test_workers_are_left_alone_when_every_key_was_kept(shimmed: Shimmed) -> None:
    assert install(shimmed, tiers='core,curation').returncode == 0
    assert not [ln for ln in shimmed.mutating_docker_calls() if ' restart ' in ln]


def test_a_made_key_restarts_no_worker_the_install_lacks(shimmed: Shimmed) -> None:
    shimmed.flag('service_keys_made')
    assert install(shimmed, tiers='core').returncode == 0
    m = shimmed.mutating_docker_calls()
    index_of(m, KEYS)
    assert not [ln for ln in m if ' restart ' in ln]


def test_a_failed_key_step_fails_the_install_and_names_the_step(shimmed: Shimmed) -> None:
    shimmed.flag('service_keys_fail')
    result = install(shimmed, tiers='core,curation')
    assert result.returncode == 8, result.stderr[-3000:]
    out = result.stdout + result.stderr
    assert 'service keys' in out
    assert './openprocessor user service-keys' in out
    assert 'is installed and healthy' not in out


def test_no_keys_are_made_in_an_unhealthy_stack(shimmed: Shimmed) -> None:
    shimmed.flag('health_down')
    result = install(shimmed, '--skip-models', tiers='core,curation')
    assert result.returncode == 8
    assert not [ln for ln in shimmed.mutating_docker_calls() if KEYS in ln]
    assert './openprocessor user service-keys' in result.stdout + result.stderr
