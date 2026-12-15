"""The card seen-at touch of the inventory writer. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import deployment_session, sql

from src.db.repos import gpu_devices


pytestmark = pytest.mark.db


def test_touching_unknown_cards_changes_nothing(pg) -> None:
    for uuid_, host in (('GPU-none', 'other-host'), ('GPU-elsewhere', 'nohost')):
        sql(
            pg,
            'INSERT INTO gpu_devices (gpu_uuid, host, nvml_index, name, compute_capability, '
            'memory_total_mib, hw_jpeg_decoder, driver_version, cuda_version, seen_at) '
            "VALUES (%s, %s, 0, 'RTX A6000', '8.6', 49140, false, '580', '13.0', "
            "timestamptz '2020-01-01 00:00:00+00')",
            uuid_,
            host,
        )
    seen = 'SELECT gpu_uuid, seen_at FROM gpu_devices WHERE gpu_uuid = ANY(%s) ORDER BY gpu_uuid'
    names = ['GPU-none', 'GPU-elsewhere']
    try:
        before = sql(pg, seen, names)
        assert len(before) == 2
        with deployment_session(pg.engine()) as session:
            gpu_devices.touch_seen(session, 'nohost', ['GPU-none'])
        assert sql(pg, seen, names) == before
    finally:
        sql(pg, 'DELETE FROM gpu_devices WHERE gpu_uuid = ANY(%s)', names)
