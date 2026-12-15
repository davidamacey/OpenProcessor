"""Plugin: the curation stack's assist runs through the real job queue wrapper.

``assist_queue`` gives the test a migrated database with the bound project's row (the VLM
and prompt configuration stay in the in-memory config repository, and published events
are captured, as the stack is built on them), a fake
broker, and a stand-in worker: every message the broker receives runs the ``assist_run``
handler in a thread through :func:`src.tasks.runtime.job_task.run_job` (the claim, the
heartbeat, the fenced terminal write), against the stack's fake item store. The heartbeat
ticks fast so a cancel reaches the running handler within a moment.
"""

from __future__ import annotations

import threading
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from tests._fake_args import one_row


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


def _run_queued(job_id: str, opensearch: Any) -> None:
    from src.config.job_kinds import KINDS
    from src.tasks import jobs_a
    from src.tasks.runtime.job_task import run_job

    async def opensearch_factory() -> Any:
        return opensearch

    run_job(KINDS['assist_run'], jobs_a.assist_run, {'opensearch': opensearch_factory}, job_id)


@pytest.fixture
def assist_queue(
    job_env: Any,
    memory_config: Any,
    captured_events: Any,
    producer: Any,
    wakes: Any,
    stack: Any,
    api_async_engine: None,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[threading.Thread]]:
    from _records_world import make_project_row
    from fixtures.job_rows import seed_default_spaces

    from src.config.project_context import bind_project, current_project
    from src.domain import job_timing
    from src.services.embedding_spaces import resolve
    from src.tasks import jobs_a_support

    # The bound project's row, under its own slug: the item space is read from the database by
    # slug, while the in-memory config store keys the activation by the same slug.
    with psycopg.connect(job_env.conninfo('super'), autocommit=True) as conn:
        conn.execute('TRUNCATE project_slugs, projects CASCADE')
    resolve.clear_cache()
    project = make_project_row(job_env, current_project().record.slug)
    seed_default_spaces(job_env, project)
    monkeypatch.setattr(current_project().record, 'id', project, raising=False)
    monkeypatch.setattr(job_timing, 'HEARTBEAT_TICK_S', 0.05)

    record = current_project().record

    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[None]:
        with bind_project(record):
            yield

    monkeypatch.setattr(jobs_a_support, 'bound_project', bound)
    # The shared curation app answers sessions with None; a queued start writes the job row.
    from src.core.db_session import get_db

    stack.client.app.dependency_overrides.pop(get_db, None)
    # The in-memory config store's endpoint has no document row, which a usage row references.
    with psycopg.connect(job_env.conninfo('super'), autocommit=True) as conn:
        endpoint_id = one_row(
            conn.execute(
                'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
                "VALUES (NULL, 'vlm_endpoint', %s, 1, 'test') RETURNING id",
                (f'ep-{uuid.uuid4().hex[:8]}',),
            )
        )[0]

    async def registered(_name: str) -> uuid.UUID:
        return endpoint_id

    monkeypatch.setattr('src.services.config_store.vlm_endpoints.endpoint_config_id', registered)
    setattr(stack, 'usage_endpoint_id', endpoint_id)  # noqa: B010 - read by the usage test
    threads: list[threading.Thread] = []

    def on_send(_task: str, job_id: str) -> None:
        thread = threading.Thread(target=_run_queued, args=(job_id, stack.items), daemon=True)
        thread.start()
        threads.append(thread)

    producer.on_send = on_send
    yield threads
    for thread in threads:
        thread.join(timeout=30)


@pytest.fixture
def doc_seams(stack: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The assist package's record seams over the stack's item documents (``stack.seed``)."""
    from curation.assist_doc_seams import DocSeams
    from curation.config_test_stack import ITEMS

    return DocSeams(lambda: stack.items.store.setdefault(ITEMS, {})).install(monkeypatch)
