"""A bare app with the playback and prepared-file routes over a real database and a temporary store.

Only the broker is replaced (every start inserts a real ``jobs`` row), and the rooted store points at a
temporary folder. The project is bound by a dependency, the way a request binds it; ``statements``
records every statement the routes ran.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from _playables import seed_video
from _signed_in import sign_in
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from fixtures.job_rows import make_project, sql
from sqlalchemy import event

from src.clients.storage.roots import RootedStore
from src.config.project_context import bind_project
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db import engine as db_engine
from src.domain import video_keys
from src.domain.wire_ids import to_wire
from src.routers.curation import library_video_playback as routes
from src.schemas.curation.library_video import PlaybackPlan
from src.services.jobs import service as job_service
from src.services.library.scope import require_library
from src.services.library.video import playback, prepared_files
from tests._fake_args import fake_arg


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import pytest

    from src.config.projects import ProjectRecord

PROJECT_KEY = 7


@dataclass
class World:
    pg: Any
    project: uuid.UUID
    photo_key: int
    image_id: uuid.UUID
    client: TestClient
    store: RootedStore
    statements: list[str] = field(default_factory=list)
    dispatched: list[uuid.UUID] = field(default_factory=list)

    def url(self, tail: str) -> str:
        return f'/videos/{to_wire(self.image_id)}/{tail}'

    def folder(self, mode: str, playable_key: int) -> Path:
        key = video_keys.playable_folder(PROJECT_KEY, self.image_id, mode, playable_key)
        return self.store.local_path_for(key, write=True)

    def workers(self, *queues: str, capabilities: str = '{}') -> None:
        for queue in queues:
            sql(
                self.pg,
                'INSERT INTO worker_capabilities (worker_id, queue, host, capabilities, seen_at) '
                "VALUES (%s, %s, 'h', %s::jsonb, now())",
                f'{queue}@h',
                queue,
                capabilities,
            )

    def writes(self) -> list[str]:
        return [
            s
            for s in self.statements
            if s.lstrip().upper().startswith(('INSERT', 'UPDATE', 'DELETE'))
        ]


def build(
    pg: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, record: ProjectRecord, **video: Any
) -> World:
    sql(pg, 'DELETE FROM worker_capabilities')  # deployment-wide: no earlier test's worker is live
    project = make_project(pg)
    photo_key, image_id = seed_video(pg, project, **video)
    bound = replace(record, id=project, lock_key=PROJECT_KEY)
    store = RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path})
    for module in (playback, prepared_files):
        monkeypatch.setattr(module, 'build_rooted_store', lambda _paths: store)
        monkeypatch.setattr(module, 'storage_root_paths', lambda: None)
    engine = db_engine.new_task_async_engine('op-test-api')
    statements: list[str] = []
    event.listen(
        engine.sync_engine,
        'before_cursor_execute',
        lambda _c, _cur, statement, *_a: statements.append(statement),
    )
    monkeypatch.setattr(db_engine, 'get_async_engine', lambda: engine)
    dispatched: list[uuid.UUID] = []
    monkeypatch.setattr(
        job_service.dispatching, 'dispatch', lambda _k, job_id: dispatched.append(job_id)
    )
    monkeypatch.setattr(job_service, 'wake', lambda _project: None)

    async def bind() -> AsyncIterator[None]:
        with bind_project(bound):
            yield

    app: FastAPI = sign_in(FastAPI())
    app.add_exception_handler(RequestRejectedError, fake_arg(request_rejected_response))
    deps = [Depends(bind), Depends(require_library)]
    app.add_api_route(
        '/videos/{image_id}/playback',
        routes.get_playback_route,
        response_model=PlaybackPlan,
        dependencies=deps,
    )
    app.add_api_route(
        '/videos/{image_id}/playback',
        routes.post_playback_route,
        methods=['POST'],
        response_model=PlaybackPlan,
        dependencies=deps,
    )
    app.add_api_route('/videos/{image_id}/remux', routes.get_video_remux_route, dependencies=deps)
    app.add_api_route(
        '/videos/{image_id}/preview', routes.get_video_preview_route, dependencies=deps
    )
    app.add_api_route(
        '/videos/{image_id}/hls/index.m3u8', routes.get_video_hls_playlist_route, dependencies=deps
    )
    app.add_api_route(
        '/videos/{image_id}/hls/{name}', routes.get_video_hls_file_route, dependencies=deps
    )
    return World(pg, project, photo_key, image_id, TestClient(app), store, statements, dispatched)
