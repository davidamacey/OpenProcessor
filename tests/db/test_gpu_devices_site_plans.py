"""The card inventory.

Each statement is captured from the function that sends it (``_site_plan.captured_sync``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, app_engine, captured_sync, check, library

from src.db.repos import gpu_devices


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


def _card(n=0):
    return {
        'gpu_uuid': f'GPU-plan-{n}',
        'host': 'planhost',
        'nvml_index': n,
        'name': 'Card',
        'compute_capability': '8.6',
        'memory_total_mib': 24000,
        'numa_node': None,
        'pcie_gen': 4,
        'pcie_width': 16,
        'hw_jpeg_decoder': True,
        'driver_version': '1',
        'cuda_version': '13',
    }


def test_the_cards_are_upserted_read_by_host_and_read_by_position(library, app_engine) -> None:
    conn, _ = library
    st = captured_sync(app_engine, lambda s: s.execute(gpu_devices.UPSERT, _card()), None)
    check(conn, st, None, count=1)
    for call in (
        lambda s: gpu_devices.on_host(s, 'planhost'),
        lambda s: gpu_devices.at_positions(s, [0, 1, 2]),
    ):
        st = captured_sync(app_engine, call, None)
        check(conn, st, None, count=1)
