"""Bake-off output lives in each project's own dir, ``default`` included.

The router serves results from, and the pruner deletes under, one
per-project path. A flat ``<state_dir>/bakeoff_out`` shared by every
project would let one project's prune delete another's results.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.curation import CurationConfig
from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import DEFAULT_SLUG, new_project_record
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path


def _record(slug: str, tmp_path: Path) -> Any:
    record = new_project_record(slug, base_curation_config())
    return replace(
        record,
        resources=replace(record.resources, bakeoff_results_dir=tmp_path / slug / 'bakeoff_jobs'),
    )


@pytest.mark.parametrize('slug', [DEFAULT_SLUG, 'alpha'])
def test_router_out_dir_is_the_projects_own(slug: str, tmp_path: Path) -> None:
    from src.routers.curation import bakeoff

    record = _record(slug, tmp_path)
    with bind_project(record):
        assert bakeoff._out_dir() == record.resources.bakeoff_results_dir / 'out'


@pytest.mark.parametrize('slug', [DEFAULT_SLUG, 'alpha'])
def test_prune_plans_the_bound_projects_own_out_dir(
    slug: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from scripts.curation import prune_training_runs

    seen: list[Path] = []

    def _plan_out(out_dir: Path, _keep: int) -> list[Any]:
        seen.append(out_dir)
        return []

    monkeypatch.setattr(prune_training_runs, 'plan_bakeoff_out_prune', _plan_out)
    monkeypatch.setattr(prune_training_runs, 'list_runs', list)
    monkeypatch.setattr(prune_training_runs, 'plan_run_prune', lambda *_a, **_kw: [])
    monkeypatch.setattr(prune_training_runs, 'collect_active_bakeoff_run_ids', set)
    monkeypatch.setattr(prune_training_runs, 'collect_trained_model_job_ids', set)

    async def _no_promotions(_slug: str) -> list[Any]:
        return []

    monkeypatch.setattr(prune_training_runs.model_registry, 'owned_live', _no_promotions)
    record = _record(slug, tmp_path)
    args = argparse.Namespace(keep_last=3, bakeoff_out_keep_last=3, apply=False)
    with bind_project(record):
        prune_training_runs._run_one_project(args)
    assert seen == [record.resources.bakeoff_results_dir / 'out']


@pytest.mark.usefixtures('export_store')
def test_export_prune_after_write_pins_the_projects_own_training_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A training run of the project pins its export: the post-export prune reads the bound
    project's ``training_runs`` rows, not a flat directory no run is ever written to."""
    from types import SimpleNamespace

    from src.services.curation import export_retention
    from src.services.curation.export_retention import prune_exports_after_write
    from src.services.curation.export_support import export_path, exports_key

    monkeypatch.setattr(export_retention, 'active_bakeoff_specs', list)

    names = [f'2026010{i}T000000Z' for i in range(1, 5)]
    for name in names:
        export_path(exports_key(name), write=True).mkdir(parents=True)
        (export_path(exports_key(name)) / 'manifest.json').write_text('{}')
    oldest = export_path(exports_key(names[0]))
    monkeypatch.setattr(export_retention, '_run_export_dirs', lambda: {str(oldest)})
    config = SimpleNamespace(export_keep_last=1)
    prune_exports_after_write(fake_as(CurationConfig, config))
    assert oldest.is_dir(), 'pruned an export a training run still uses'
    assert not export_path(exports_key(names[1])).exists()


def test_the_results_directory_keeps_its_on_disk_path(tmp_path: Path) -> None:
    """Results already on disk under ``bakeoff_jobs`` must still be found."""
    from src.config.projects import resources_for_new

    base = base_curation_config()
    resources = resources_for_new('alpha', base)
    assert resources.bakeoff_results_dir == base.state_dir / 'projects' / 'alpha' / 'bakeoff_jobs'
