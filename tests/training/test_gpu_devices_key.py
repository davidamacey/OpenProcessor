"""``gpu_devices`` is one row per card per host: two containers that share a card keep their own rows.

Offline: the model, the upsert's conflict target and the heartbeat's touch name the host. The rows on
a real database are covered by ``tests/training/test_trainer_reachability_celery.py`` and
``tests/training/test_reserve_by_uuid.py``.
"""

from __future__ import annotations

from sqlalchemy import inspect

from src.db.base import Base
from src.db.models.jobs import GpuDevice, GpuReservation
from src.db.repos import gpu_devices
from src.tasks.runtime import inventory


def test_the_key_is_card_and_host() -> None:
    assert [c.name for c in inspect(GpuDevice).primary_key] == ['gpu_uuid', 'host']


def test_a_reservation_is_one_row_per_card_and_names_no_device_row() -> None:
    assert [c.name for c in inspect(GpuReservation).primary_key] == ['gpu_uuid']
    table = Base.metadata.tables['gpu_reservations']
    assert not [fk for fk in table.foreign_keys if fk.column.table.name == 'gpu_devices']


def test_the_upsert_conflicts_on_card_and_host_and_never_rewrites_the_host() -> None:
    sql = str(gpu_devices.UPSERT)
    assert 'ON CONFLICT (gpu_uuid, host) DO UPDATE' in sql
    assert 'host = excluded.host' not in sql


def test_the_heartbeat_touches_only_the_rows_of_its_own_host() -> None:
    assert 'host = :host' in str(inventory._TOUCH_DEVICES)
