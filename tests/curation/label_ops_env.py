"""The real curation app over the record, for label-operation tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from _class_registry_fake import InMemoryRegistry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.project_context import current_project_id


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from src.services.curation.label_ops.store import StoredStatus


@dataclass
class OpsEnv:
    client: TestClient
    registry: InMemoryRegistry
    class_ids: dict[str, int]
    prefix: str

    def _run_job(self, job_id: str, runner: Any) -> Any:
        """Run a queued job's handler body in this process, as the worker would."""
        from curation.queued_label import run_job

        return asyncio.run(run_job(job_id, runner))

    def queue_label(self, class_name: str, **target: Any) -> Any:
        """Queue a relabel and leave its job active (a writer that has not finished)."""
        body = {'class_id': self.class_ids[class_name], **target}
        return self.client.put(f'{self.prefix}/crops/batch_label', json=body)

    def end_job(self, job_id: str) -> None:
        """End a job that was left active, as the reaper would a dead writer."""
        import uuid

        from src.services.jobs.service import cancel_job

        async def go() -> None:
            from src.db.session import async_session_factory

            async with async_session_factory()() as session:
                await cancel_job(
                    session, uuid.UUID(job_id), current_project_id(), requested_by='test'
                )

        asyncio.run(go())

    def _written(self, accepted: dict[str, Any]) -> dict[str, Any]:
        from curation.queued_label import written

        return asyncio.run(written(accepted))

    def _answer(self, resp: Any) -> dict[str, Any]:
        body = resp.json()
        if resp.status_code == 202:
            return self._written(body)
        if body.get('op_id', 1) is None:  # an empty selection queues nothing
            return {'updated': 0, 'op_id': None}
        return body  # a dry run

    def label(self, class_name: str, **target: Any) -> dict[str, Any]:
        body = {'class_id': self.class_ids[class_name], **target}
        resp = self.client.put(f'{self.prefix}/crops/batch_label', json=body)
        assert resp.status_code in (200, 202), resp.text
        return self._answer(resp)

    def serve(self, n_clusters: int = 2) -> list[str]:
        """Give the project a serving item partition; the cluster uids, in display order."""
        from curation.serving_partition import serve_clusters

        _, uids = asyncio.run(serve_clusters(n_clusters))
        return [str(u) for u in uids]

    def move(self, cluster_uid: str, **target: Any) -> dict[str, Any]:
        resp = self.client.post(
            f'{self.prefix}/crops/move', json={'cluster_uid': cluster_uid, **target}
        )
        assert resp.status_code in (200, 202), resp.text
        return self._answer(resp)

    def undo(self, op_id: str, *, dry_run: bool | None = False) -> Any:
        from types import SimpleNamespace

        from src.services.curation.label_ops.undo import run_undo

        body = {} if dry_run is None else {'dry_run': dry_run}
        resp = self.client.post(f'{self.prefix}/label_ops/{op_id}/undo', json=body)
        if resp.status_code != 202:
            return resp
        result = self._run_job(resp.json()['job_id'], run_undo)
        return SimpleNamespace(status_code=200, json=lambda: result, text=str(result))

    def list_ops(self, **params: Any) -> Any:
        return self.client.get(f'{self.prefix}/label_ops', params=params)

    def record(self, op_id: str) -> dict[str, Any]:
        """The stored record of an operation (its row), as the store reads it."""
        from src.services.curation.label_ops import store

        return asyncio.run(store.read_op(op_id)).model_dump(mode='json')

    def set_status(self, op_id: str, status: StoredStatus) -> None:
        """Rewrite the stored status, to stand in for a writer that died mid-way."""
        from src.services.curation.label_ops import store

        async def rewrite() -> None:
            record = await store.read_op(op_id)
            record.status = status
            await store.save_op(record)

        asyncio.run(rewrite())

    def row_count(self) -> int:
        from src.db.repos.records import list_label_operations
        from src.db.session import async_session_factory, project_tx

        async def count() -> int:
            project_id = current_project_id()
            async with async_session_factory()() as session, project_tx(session, project_id):
                return len(await list_label_operations(session, project_id, limit=1000))

        return asyncio.run(count())


def build_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OpsEnv:
    from _curation_app import SCOPED, mount_curation_routers

    import src.config.curation_accessors as accessors
    from src.routers.curation import _common, crops_write, router

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    accessors.base_curation_config.cache_clear()
    registry = InMemoryRegistry()
    class_ids = {name: registry.add(name) for name in ('widget', 'gadget', 'gizmo')}
    monkeypatch.setattr(crops_write, 'get_class_registry', lambda: registry)
    app = mount_curation_routers(FastAPI(), router)
    app.dependency_overrides[_common._registry_dep] = lambda: registry
    return OpsEnv(TestClient(app, raise_server_exceptions=False), registry, class_ids, SCOPED)
