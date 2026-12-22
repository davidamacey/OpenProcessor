"""Readiness with models that load by set: a required model only has to be loadable, except a start-list one that
is still loading."""

from __future__ import annotations

import pytest

from src.services.models import model_readiness as mr


STARTED = ['yolo26_small_trt', 'pe_image_encoder', 'pe_crop_encoder']
NOT_STARTED = ['scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8']


def _ready(name: str) -> dict[str, str]:
    return {'name': name, 'version': '1', 'state': 'READY', 'reason': ''}


def _unloaded(name: str) -> dict[str, str]:
    return {'name': name, 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'unloaded'}


@pytest.fixture(autouse=True)
def _standard_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_FOOTPRINT', 'standard')
    monkeypatch.setenv('OP_MODEL_PRELOAD', ','.join(STARTED))


def _not_ready(index: list[dict[str, str]]) -> list[str]:
    required = [*STARTED, *NOT_STARTED]
    return [
        row['name']
        for row in mr.models_not_ready(index, required, mr.on_demand_model_names(index, required))
    ]


def test_a_required_model_outside_the_start_list_is_loadable_not_awaited() -> None:
    index = [_ready(n) for n in STARTED] + [_unloaded(n) for n in NOT_STARTED]
    assert _not_ready(index) == []


def test_a_required_model_that_is_not_in_the_repository_still_fails() -> None:
    index = [_ready(n) for n in STARTED] + [_unloaded(NOT_STARTED[0])]
    assert _not_ready(index) == [NOT_STARTED[1]]


def test_a_required_model_whose_load_failed_still_fails() -> None:
    broken = {
        'name': NOT_STARTED[1],
        'version': '1',
        'state': 'UNAVAILABLE',
        'reason': 'load failed: no such file',
    }
    index = [_ready(n) for n in STARTED] + [_unloaded(NOT_STARTED[0]), broken]
    assert _not_ready(index) == [NOT_STARTED[1]]


def test_a_model_of_the_start_list_is_awaited_while_it_loads() -> None:
    loading = {'name': STARTED[0], 'version': '1', 'state': 'LOADING', 'reason': ''}
    index = [loading] + [_ready(n) for n in [*STARTED[1:], *NOT_STARTED]]
    assert _not_ready(index) == [STARTED[0]]


@pytest.mark.parametrize(
    'row', [_unloaded(STARTED[0]), {**_ready(STARTED[0]), 'state': 'UNLOADING'}]
)
def test_an_evicted_model_of_the_start_list_is_served_on_its_next_use(row: dict[str, str]) -> None:
    index = [row] + [_ready(n) for n in [*STARTED[1:], *NOT_STARTED]]
    assert _not_ready(index) == []


def test_a_required_model_whose_engine_was_never_built_still_fails() -> None:
    never_built = {
        'name': NOT_STARTED[1],
        'version': '',
        'state': 'UNAVAILABLE',
        'reason': 'unloaded',
    }
    index = [_ready(n) for n in STARTED] + [_unloaded(NOT_STARTED[0]), never_built]
    assert _not_ready(index) == [NOT_STARTED[1]]
