"""A fresh install's first `start` must not race on its empty named volumes.

Docker copies an image folder's files into an EMPTY named volume when the first container mounts
it, and each container that finds it empty copies on its own; two copies at once end in
"failed to mkdir <volume>/_data/projects: file exists" (moby/moby#43068, #47021, docker/compose#12305).
A subpath mount needs its folder to exist before the mount (Docker volumes docs, `volume-subpath`).
The documented pattern is a one-shot service that populates the volumes, with every mounter waiting
for `service_completed_successfully` (Compose spec, depends_on).

These tests parse the compose files; no Docker runs.
"""

from __future__ import annotations

from typing import Any

from compose._helpers import _services


SHARED_VOLUMES = ('openprocessor-state', 'openprocessor-store')
INIT = 'volumes-init'


def _mounted_volumes(service: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for entry in service.get('volumes') or []:
        source = entry.get('source') if isinstance(entry, dict) else str(entry).split(':')[0]
        if source in SHARED_VOLUMES:
            names.add(source)
    return names


def _mounters() -> dict[str, set[str]]:
    return {
        name: volumes
        for name, svc in _services().items()
        if name != INIT and (volumes := _mounted_volumes(svc))
    }


def test_the_mounters_are_found() -> None:
    assert {'api', 'frame-engine', 'api-py', 'jobs-worker', 'curation-trainer'} <= set(_mounters())


def test_a_one_shot_service_populates_both_shared_volumes() -> None:
    init = _services()[INIT]
    assert init['restart'] == 'no'
    assert _mounted_volumes(init) == set(SHARED_VOLUMES)
    command = ' '.join(init['command'])
    for folder in (
        '/var/lib/openprocessor/projects',
        '/var/lib/openprocessor/training_runs',
        '/data/store/landing',
    ):
        assert folder in command
    assert 'mkdir -p' in command


def test_the_init_service_starts_from_the_api_image_that_owns_those_folders() -> None:
    assert _services()[INIT]['image'] == _services()['api-py']['image']


def test_every_mounter_waits_for_the_init_service_to_complete() -> None:
    bad = {
        name: (_services()[name].get('depends_on') or {}).get(INIT)
        for name in _mounters()
        if (_services()[name].get('depends_on') or {}).get(INIT)
        != {'condition': 'service_completed_successfully'}
    }
    assert not bad, f'copy-up and subpath mkdir race unless these wait for {INIT}: {bad}'


def test_the_init_service_depends_on_nothing_that_mounts_the_volumes() -> None:
    depends = set(_services()[INIT].get('depends_on') or {})
    assert not depends & set(_mounters())
