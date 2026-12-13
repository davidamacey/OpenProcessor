"""The database side of the GPU card inventory: ``gpu_devices`` and ``worker_capabilities``.

``src.tasks.runtime.gpu_app`` reads the cards and calls a registered writer; this is that writer.
Both tables are deployment data without row-level security, so the upserts need no project
scope (``deployment_tx`` is used because the module is on the allow-list and the session helper
requires a scope). Review RN-8 of the schema plan: it touches only these two tables. The writes run from
worker signals and the inventory thread, outside any task, so each binds the system actor itself.
"""

from __future__ import annotations

import socket
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from src.db.engine import get_sync_engine
from src.db.repos import gpu_devices, worker_liveness
from src.db.session import sync_deployment_tx, system_actor


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from src.tasks.runtime.gpu_app import GpuDevice


class DbInventoryWriter:
    """Writes the inventory through the child's sync engine."""

    def __init__(self, queue: str) -> None:
        self.queue = queue

    def _session(self) -> Session:
        return Session(get_sync_engine(), expire_on_commit=False)

    @contextmanager
    def _write(self, reason: str) -> Iterator[Session]:
        with (
            system_actor(reason),
            self._session() as session,
            sync_deployment_tx(session, reason),
        ):
            yield session

    def upsert_devices(self, devices: Sequence[GpuDevice]) -> None:
        cards = [
            gpu_devices.Card(
                gpu_uuid=d.gpu_uuid,
                host=d.host,
                nvml_index=d.nvml_index,
                name=d.name,
                compute_capability=d.compute_capability,
                memory_total_mib=d.memory_total_mib,
                numa_node=d.numa_node,
                pcie_gen=d.pcie_gen,
                pcie_width=d.pcie_width,
                hw_jpeg_decoder=d.hw_jpeg_decoder,
                driver_version=d.driver_version,
                cuda_version=d.cuda_version,
            )
            for d in devices
        ]
        with self._write('gpu inventory upsert') as session:
            gpu_devices.upsert(session, cards)

    def touch_devices(self, uuids: Sequence[str]) -> None:
        with self._write('gpu inventory refresh') as session:
            gpu_devices.touch_seen(session, socket.gethostname(), uuids)

    def record_capabilities(self, capabilities: dict[str, Any]) -> None:
        with self._write('worker capabilities') as session:
            worker_liveness.touch(session, self.queue, socket.gethostname(), capabilities)
