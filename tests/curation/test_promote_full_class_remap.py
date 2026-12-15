"""Root-cause fix: a full-class promote must build ``labels.txt`` from the
run's own ``class_remap.json`` (dense export id -> registry id/name), never
from the live/pinned registry keyed by registry id directly.

``_build_export_id_map`` (``src/services/curation/export_support.py``)
skips deprecated classes and renumbers the survivors ``0..N-1`` in ascending
registry-id order. A registry with any gap or deprecated class therefore
has dense id != registry id for every class after the gap -- a full-class
promote that used the registry directly silently shifted every class name after
the gap; a run with no resolvable remap is refused instead.

These tests exercise ``POST /curation/train/promote/{job_id}`` end to end
(``promote_yolo26`` mocked, same pattern as
``test_promote_registry_pin.py``) so the assertion is on the exact
``class_id_to_name`` map the router hands to the promoter.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from _train_run_fakes import install_run_fakes
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation._promote_start_fake import install as install_start_fake, no_database


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def fake_opensearch() -> AsyncMock:
    fake = AsyncMock()
    fake.search = AsyncMock(
        return_value={
            'hits': {'hits': [], 'total': {'value': 0}},
            'aggregations': {'by_class': {'buckets': []}},
        }
    )
    fake.count = AsyncMock(return_value={'count': 0})
    return fake


@pytest.fixture
def run_fakes(monkeypatch: pytest.MonkeyPatch) -> Any:
    return install_run_fakes(monkeypatch)


@pytest.fixture
def app_client(
    fake_opensearch: AsyncMock,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
):
    no_database(monkeypatch)

    from src.routers.curation.train import router as curation_train_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_train_router)

    with TestClient(app) as client:
        yield client


def _gapped_registry():
    """Registry ids {0, 2, 5} -- id 1 is deprecated (a middle gap)."""

    class _Entry:
        def __init__(self, class_id: int, class_name: str, deprecated: bool = False) -> None:
            self.class_id = class_id
            self.class_name = class_name
            self.deprecated = deprecated

    class _Snapshot:
        classes = [
            _Entry(0, 'car'),
            _Entry(1, 'retired_class', deprecated=True),
            _Entry(2, 'truck'),
            _Entry(5, 'van'),
        ]

    class _Reg:
        async def snapshot(self, *_a: Any, **_k: Any) -> Any:
            return self.load()

        def load(self) -> _Snapshot:
            return _Snapshot()

    return _Reg()


def _mock_promote(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any], _triton_name: str
) -> None:
    install_start_fake(monkeypatch, captured)


def test_full_class_promote_uses_class_remap_over_a_registry_gap(
    run_fakes: Any, app_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This must FAIL on pre-fix code: the trainer never wrote a full-class
    ``class_remap.json``, so ``resolve_class_remap`` always returned
    ``source='none'`` here and the router built ``labels.txt`` straight
    from the (gapped) registry -- dense id 1 (registry id 2, ``truck``)
    would have been labelled with registry id 1's name (the deprecated
    class) instead.
    """
    job_id = 'gap-job'
    checkpoint_dir = tmp_path / 'runs' / job_id / 'weights'
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / 'best.pt').write_bytes(b'not-a-real-checkpoint')
    # Dense export id -> registry id, exactly as write_full_class_remap
    # (docker/trainer/dataset_prep.py) would have produced for this export.
    (checkpoint_dir / 'class_remap.json').write_text(
        json.dumps(
            {
                'original_to_new': {'0': 0, '2': 1, '5': 2},
                'new_to_original': {'0': 0, '1': 2, '2': 5},
                'single_cls': False,
                'names': ['car', 'truck', 'van'],
                'include_classes': None,
            }
        )
    )
    run_fakes.specs[job_id] = {'job_id': job_id, 'dataset_export_dir': '/data/exports/gap'}

    monkeypatch.setattr(
        'src.services.curation.registry_access.get_class_registry', _gapped_registry
    )

    from src.services.training.job_models import TrainJobStatus

    fake_status = TrainJobStatus(
        job_id=job_id,
        state='finished',
        checkpoint_path=str(checkpoint_dir / 'best.pt'),
        eval={'map50': 0.90, 'per_class': []},
    )

    async def _fake_read_status(jid: str) -> TrainJobStatus | None:
        return fake_status if jid == job_id else None

    monkeypatch.setattr('src.services.training.jobs.read_status', _fake_read_status)

    captured: dict[str, Any] = {}
    _mock_promote(monkeypatch, captured, 'yolo26m_gap_test')

    r = app_client.post(
        '/curation/projects/default/train/promote/gap-job',
        json={'triton_name': 'yolo26m_gap_test'},
    )
    assert r.status_code == 202, r.text

    class_id_to_name = captured['class_id_to_name']
    assert class_id_to_name == {0: 'car', 1: 'truck', 2: 'van'}


def test_a_promote_without_a_class_remap_is_refused_and_force_does_not_bypass(
    run_fakes: Any, app_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No class_remap.json anywhere: the trainer has written one for every run since v0.4.0, so a
    run without it is refused whatever the registry looks like (class identity is the name)."""
    job_id = 'gap-no-remap-job'
    run_fakes.specs[job_id] = {'job_id': job_id, 'dataset_export_dir': '/data/exports/gap'}
    monkeypatch.setattr(
        'src.services.curation.registry_access.get_class_registry', _gapped_registry
    )

    from src.services.training.job_models import TrainJobStatus

    fake_status = TrainJobStatus(
        job_id=job_id,
        state='finished',
        checkpoint_path=f'/jobs/{job_id}/best.pt',
        eval={'map50': 0.90, 'per_class': []},
    )

    async def _fake_read_status(jid: str) -> TrainJobStatus | None:
        return fake_status if jid == job_id else None

    monkeypatch.setattr('src.services.training.jobs.read_status', _fake_read_status)

    for body in ({}, {'force': True}):
        r = app_client.post(
            '/curation/projects/default/train/promote/gap-no-remap-job',
            json={'triton_name': 'yolo26m_gap_no_remap', **body},
        )
        assert r.status_code == 422, r.text
        detail = r.json()['detail']
        assert detail['failures'][0]['code'] == 'class_remap_missing'
        assert detail['force_allowed'] is False


def test_promote_force_is_accepted_as_a_query_parameter_too(
    run_fakes: Any, app_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#128: ``?force=true`` (as on train/start) bypasses the score gate like the body field."""
    job_id = 'low-score-query-force-job'
    checkpoint_dir = tmp_path / 'runs' / job_id / 'weights'
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / 'best.pt').write_bytes(b'not-a-real-checkpoint')
    (checkpoint_dir / 'class_remap.json').write_text(
        json.dumps(
            {
                'original_to_new': {'0': 0, '2': 1, '5': 2},
                'new_to_original': {'0': 0, '1': 2, '2': 5},
                'single_cls': False,
                'names': ['car', 'truck', 'van'],
                'include_classes': None,
            }
        )
    )
    run_fakes.specs[job_id] = {'job_id': job_id, 'dataset_export_dir': '/data/exports/gap'}
    monkeypatch.setattr(
        'src.services.curation.registry_access.get_class_registry', _gapped_registry
    )

    from src.services.training.job_models import TrainJobStatus

    fake_status = TrainJobStatus(
        job_id=job_id,
        state='finished',
        checkpoint_path=str(checkpoint_dir / 'best.pt'),
        eval={'map50': 0.10, 'per_class': []},
    )

    async def _fake_read_status(jid: str) -> TrainJobStatus | None:
        return fake_status if jid == job_id else None

    monkeypatch.setattr('src.services.training.jobs.read_status', _fake_read_status)
    captured: dict[str, Any] = {}
    _mock_promote(monkeypatch, captured, 'yolo26m_qforce')

    url = f'/curation/projects/default/train/promote/{job_id}'
    refused = app_client.post(url, json={'triton_name': 'yolo26m_qforce'})
    assert refused.status_code == 422, refused.text
    assert '?force=true' in refused.json()['detail']['override']

    r = app_client.post(url + '?force=true', json={'triton_name': 'yolo26m_qforce'})
    assert r.status_code == 202, r.text
    assert captured['payload'].force is True
