"""The footprint run's result maths and the VRAM ballast's sizing."""

from __future__ import annotations

import pytest

from scripts.bench import vram_ballast as vb
from scripts.bench.footprint import run


GIB = 1024**3


def _sample(ws_gib: float, avail: int, **extra: object) -> dict[str, object]:
    return {
        'containers': {'a': {}, 'b': {}},
        'stack_working_set_bytes': int(ws_gib * GIB),
        'mem_available_mib': avail,
        **extra,
    }


def test_build_result_names_the_metrics_of_the_bars() -> None:
    rest = [_sample(4.0, 9000), _sample(4.4, 8800)]
    busy_run = [
        _sample(5.5, 3000, vram_by_container_mib={'t': 2048}, periodic_queue_len=0),
        _sample(
            6.1,
            2500,
            vram_by_container_mib={'t': 2560, 'f': 512},
            periodic_queue_len=2,
            valkey_used_memory=10,
            valkey_maxmemory=100,
        ),
        _sample(5.0, 4000, periodic_queue_len=0),
    ]
    summary = {'total': 10_000, 'images_per_s': 2.0, 'failed': 0}
    idle = {'timeline_photos': {'p95_ms': 120.0, 'failed': 0.0}}
    busy = {'timeline_photos': {'p95_ms': 400.0, 'failed': 0.0}}
    r = run.build_result(
        rest=rest, run=busy_run, summary=summary, idle=idle, busy=busy, every_s=1.0
    )
    assert r['always_on_containers'] == 2
    assert r['stack_rest_gib'] == pytest.approx(4.4)
    assert r['stack_peak_gib'] == pytest.approx(6.1)
    assert r['vm_floor_min_mem_available_mib'] == 2500
    assert r['vram_peak_gib'] == pytest.approx(3.0)
    assert r['photos_per_min'] == pytest.approx(120.0)
    assert r['periodic_wait_p95_s'] == pytest.approx(1.0)
    assert r['valkey_peak_pct_of_max'] == pytest.approx(10.0)
    assert r['timeline_photos_p95_ms'] == 120.0
    assert r['timeline_photos_busy_p95_ms'] == 400.0


def test_vram_falls_back_to_the_rise_of_the_card_where_nvml_has_no_per_process_figure() -> None:
    samples = [{'gpu_mem_mib': [3000, 100]}, {'gpu_mem_mib': [5048, 100]}]
    assert run.vram_peak_gib(samples) == pytest.approx(2.0)
    assert run.vram_peak_gib([]) == 0.0


def test_valkey_peak_is_none_without_a_cap() -> None:
    assert run.valkey_peak_pct([{'valkey_used_memory': 5, 'valkey_maxmemory': 0}]) is None


def test_ballast_holds_all_but_the_budget() -> None:
    free = 40 * GIB
    assert vb.bytes_to_hold(free=free, hold_gib=None, leave_free_gib=12) == 28 * GIB
    assert vb.bytes_to_hold(free=free, hold_gib=5, leave_free_gib=None) == 5 * GIB


@pytest.mark.parametrize(
    ('hold', 'leave', 'msg'),
    [
        (None, None, 'exactly one'),
        (1, 1, 'exactly one'),
        (99, None, 'only'),
        (60, None, 'only'),
        (None, 50, 'nothing to hold'),
    ],
)
def test_ballast_refuses_what_it_cannot_do(
    hold: float | None, leave: float | None, msg: str
) -> None:
    with pytest.raises(ValueError, match=msg):
        vb.bytes_to_hold(free=40 * GIB, hold_gib=hold, leave_free_gib=leave)
