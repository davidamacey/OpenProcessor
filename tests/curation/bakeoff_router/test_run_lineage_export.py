"""A bake-off over a finished run finds the export the run trained on by the name in its lineage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from curation.bakeoff_router._helpers import (
    LIVE_REMAP,
    _live_export,
    _post_run,
    export_ref_in,
    make_run,
)


if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient


def test_a_single_class_export_is_found_by_profile_and_name(
    env: dict[str, Any], client: TestClient
) -> None:
    d = _live_export(env, 'plates/20260924T233203Z')
    make_run(env, 'run5', export_dir=d, class_remap=LIVE_REMAP)

    r = _post_run(
        client,
        {'datasets': [{'id': 'run:run5'}], 'models': [{'source': 'run', 'run_id': 'run5'}]},
    )

    assert r.status_code == 200, r.text
    assert [ds['id'] for ds in r.json()['datasets']] == ['export:plates/20260924T233203Z']


def test_the_run_spec_names_the_export_when_the_manifest_lineage_does_not(
    env: dict[str, Any], client: TestClient
) -> None:
    d = _live_export(env)
    make_run(env, 'run5', export_dir=d, class_remap=LIVE_REMAP)
    fakes = env['run_fakes']
    fakes.manifests['run5']['lineage'].pop('export')
    fakes.specs['run5']['dataset_export'] = export_ref_in(env['exports'], d)

    r = _post_run(
        client,
        {'datasets': [{'id': 'run:run5'}], 'models': [{'source': 'run', 'run_id': 'run5'}]},
    )

    assert r.status_code == 200, r.text
    assert [ds['id'] for ds in r.json()['datasets']] == ['export:20260924T233203Z']


def test_a_run_whose_export_is_gone_trains_on_no_export_the_bakeoff_can_find(
    env: dict[str, Any], client: TestClient, tmp_path: Path
) -> None:
    d = _live_export(env)
    make_run(env, 'run5', export_dir=d, class_remap=LIVE_REMAP)
    for child in sorted(d.rglob('*'), reverse=True):
        child.unlink() if child.is_file() else child.rmdir()
    d.rmdir()

    r = _post_run(
        client,
        {'datasets': [{'id': 'run:run5'}], 'models': [{'source': 'run', 'run_id': 'run5'}]},
    )

    assert r.status_code == 400
    assert 'export root' in r.json()['detail']
