"""``scripts/curation/requeue_regions.py``: a thin client of the unified reprocess (lane S9e-ii).

The script builds no search client: it hands the request to ``apply_reprocess`` (which reads and writes
the record) and prints what that selected. The reprocess service is replaced here; the selection and the
lock rule are held by ``tests/curation/test_region_requeue.py`` and the reprocess tests.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.services.curation.reprocess_models import (
    ReprocessRequest,
    ReprocessResponse,
    ReprocessScopeResult,
    ReprocessTargets,
)


if TYPE_CHECKING:
    from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'curation' / 'requeue_regions.py'


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location('curation_requeue_regions_cli_test', SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(**kw: Any) -> argparse.Namespace:
    return argparse.Namespace(
        **{
            'status': 'detection_failed',
            'missing_status': False,
            'target': 'pending_detection',
            'dry_run': True,
            **kw,
        }
    )


def _request() -> ReprocessRequest:
    return ReprocessRequest(
        targets=ReprocessTargets(filter={'region_status': ['detection_failed']}),
        scopes=['region'],
    )


def _service(monkeypatch: pytest.MonkeyPatch, mod: ModuleType, selected: int) -> list[bool]:
    seen: list[bool] = []

    async def apply_reprocess(request: ReprocessRequest, **_kwargs: Any) -> ReprocessResponse:
        seen.append(request.dry_run)
        scope = ReprocessScopeResult(scope='region', selected=selected, queued=selected)
        return ReprocessResponse(dry_run=request.dry_run, scopes=[scope])

    monkeypatch.setattr(mod, 'apply_reprocess', apply_reprocess)
    monkeypatch.setattr(mod, 'get_active_region_profile', lambda: object())
    return seen


def test_the_script_builds_no_search_client() -> None:
    mod = _load()
    assert not hasattr(mod, 'make_script_opensearch')
    assert not hasattr(mod, 'DEFAULT_OPENSEARCH')
    assert '--opensearch-url' not in SCRIPT.read_text()


@pytest.mark.asyncio
async def test_a_dry_run_plans_once_and_prints_the_cohort(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load()
    seen = _service(monkeypatch, mod, selected=7)
    assert await mod._async_main(_args(), _request()) == 0
    assert seen == [True]
    out = capsys.readouterr().out
    assert '7 items selected' in out
    assert 'Dry-run only' in out


@pytest.mark.asyncio
async def test_apply_plans_then_queues_the_cohort(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load()
    seen = _service(monkeypatch, mod, selected=7)
    assert (
        await mod._async_main(
            _args(dry_run=False), _request().model_copy(update={'dry_run': False})
        )
        == 0
    )
    assert seen == [True, False]
    assert 'queued=7' in capsys.readouterr().out


@pytest.mark.asyncio
async def test_an_empty_cohort_queues_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load()
    seen = _service(monkeypatch, mod, selected=0)
    assert await mod._async_main(_args(dry_run=False), _request()) == 0
    assert seen == [True]


@pytest.mark.asyncio
async def test_a_refused_selection_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = _load()

    async def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise mod.ReprocessTargetsError('narrow it')

    monkeypatch.setattr(mod, 'apply_reprocess', refuse)
    assert await mod._async_main(_args(), _request()) == 2
    assert 'error: narrow it' in capsys.readouterr().err
