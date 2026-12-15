"""Chapter 9 (lane L-QR): the quarantine overlay opens the named source folder in the front alone.

Every source mount of the shipped compose is read-only. ``deploy/compose/docker-compose.quarantine.yml`` replaces the
front's mount of the folder the person names with a writable one and changes nothing else.

Docs: https://docs.docker.com/reference/cli/docker/compose/config/ (the merged render),
https://docs.docker.com/reference/compose-file/merge/ (a ``volumes`` entry merges by its container path).
"""

from __future__ import annotations

from typing import Any

from compose._helpers import REPO_ROOT, render


OVERLAY = ('docker-compose.yml', 'deploy/compose/docker-compose.quarantine.yml')
ROOT_TARGET = '/data/keys/source_root'
PY_ROOT = '/data/source'
"""Where api-py and the workers read the same sources folder."""
ALIAS_TARGET = '/data/keys/archive'
HOST = '/srv/test/photos'
SOURCE_TARGET_PREFIXES = ('/data/keys/', '/data/source')


def _source_mounts(services: dict[str, Any]) -> dict[str, dict[str, bool]]:
    """Service -> {container path of a source folder: writable} for every mount of a source folder."""
    found: dict[str, dict[str, bool]] = {}
    for name, service in services.items():
        for volume in service.get('volumes') or []:
            target = volume.get('target', '')
            if target.startswith(SOURCE_TARGET_PREFIXES) and not target.endswith('/project_state'):
                found.setdefault(name, {})[target] = not volume.get('read_only')
    return found


def _without_volumes(service: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in service.items() if k != 'volumes'}


def test_without_the_overlay_every_source_mount_is_read_only_everywhere() -> None:
    mounts = _source_mounts(render({}))
    assert {'api', 'api-py', 'frame-engine'} <= set(mounts)
    writable = {(s, t) for s, m in mounts.items() for t, rw in m.items() if rw}
    assert not writable


def test_the_overlay_opens_exactly_the_named_target_in_the_front() -> None:
    base = render({})
    merged = render({'OP_QUARANTINE_SOURCE_HOST': HOST}, *OVERLAY)
    writable = {(s, t) for s, m in _source_mounts(merged).items() for t, rw in m.items() if rw}
    assert writable == {('api', ROOT_TARGET)}
    volumes = {v['target']: v for v in merged['api']['volumes']}
    assert volumes[ROOT_TARGET]['source'] == HOST
    assert volumes[ROOT_TARGET]['type'] == 'bind'
    # the base entry was replaced, not duplicated, and the rest of the front is untouched
    assert [v['target'] for v in merged['api']['volumes']].count(ROOT_TARGET) == 1
    assert len(merged['api']['volumes']) == len(base['api']['volumes'])
    assert _without_volumes(merged['api']) == _without_volumes(base['api'])
    assert merged['api']['read_only'] is True
    assert merged['api']['cap_drop'] == ['ALL']


def test_the_overlay_changes_no_other_service_volume_or_source() -> None:
    base = render({})
    merged = render({'OP_QUARANTINE_SOURCE_HOST': HOST}, *OVERLAY)
    assert set(merged) == set(base)
    for name in base:
        if name != 'api':
            assert merged[name] == base[name], name
    untouched = [v for v in merged['api']['volumes'] if v['target'] != ROOT_TARGET]
    assert untouched == [v for v in base['api']['volumes'] if v['target'] != ROOT_TARGET]


def test_an_alias_folder_is_added_writable_and_the_default_root_stays_read_only() -> None:
    merged = render(
        {'OP_QUARANTINE_SOURCE_HOST': HOST, 'OP_QUARANTINE_SOURCE_TARGET': ALIAS_TARGET}, *OVERLAY
    )
    mounts = _source_mounts(merged)
    assert mounts['api'][ALIAS_TARGET] is True
    assert mounts['api'][ROOT_TARGET] is False
    others = {s: m for s, m in mounts.items() if s != 'api'}
    assert not any(rw for m in others.values() for rw in m.values())


def _host_at_root(services: dict[str, Any], name: str, target: str) -> str:
    (source,) = [v['source'] for v in services[name]['volumes'] if v.get('target') == target]
    return str(source)


def test_by_default_the_front_opens_the_same_host_folder_the_other_services_read() -> None:
    """FX3b F7: the overlay's host defaults to OP_SOURCE_ROOT_HOST, so the front and api-py read one
    folder at the sources root."""
    for env in ({}, {'OP_SOURCE_ROOT_HOST': HOST}):
        merged = render(env, *OVERLAY)
        base = render(env)
        front = _host_at_root(merged, 'api', ROOT_TARGET)
        assert front == _host_at_root(base, 'api', ROOT_TARGET), env
        assert front == _host_at_root(merged, 'api-py', PY_ROOT), env
        assert _source_mounts(merged)['api'][ROOT_TARGET] is True


def test_another_host_folder_with_the_default_target_splits_the_front_from_the_workers() -> None:
    """The mismatch the overlay's header warns about: Compose renders it, so the docs must say it."""
    merged = render(
        {'OP_SOURCE_ROOT_HOST': '/srv/test/other', 'OP_QUARANTINE_SOURCE_HOST': HOST}, *OVERLAY
    )
    assert _host_at_root(merged, 'api', ROOT_TARGET) == HOST
    assert _host_at_root(merged, 'api-py', PY_ROOT) == '/srv/test/other'
    header = (REPO_ROOT / OVERLAY[1]).read_text()
    assert 'do NOT set OP_QUARANTINE_SOURCE_HOST to another folder' in header


def test_the_overlay_names_the_front_alone() -> None:
    import yaml

    document = yaml.safe_load((REPO_ROOT / OVERLAY[1]).read_text())
    assert list(document['services']) == ['api']
    assert set(document['services']['api']) == {'volumes'}


def test_on_the_home_layout_the_combined_api_opens_only_the_named_target() -> None:
    """The combined `api` also reads the folder read-only at /data/source for its Python members; the
    overlay opens the front's target and leaves the Python one read-only."""
    home = (
        'docker-compose.yml',
        'deploy/compose/docker-compose.home.yml',
        'deploy/compose/docker-compose.quarantine.yml',
    )
    merged = render({'OP_QUARANTINE_SOURCE_HOST': HOST}, *home, profiles=())
    writable = {(s, t) for s, m in _source_mounts(merged).items() for t, rw in m.items() if rw}
    assert writable == {('api', ROOT_TARGET)}
    assert _source_mounts(merged)['api'][PY_ROOT] is False
