"""The threads of an S3 scan pass act as whoever started the pass.

A pool thread does not inherit the context of the thread that submits to it (Python docs, ``contextvars``:
"asyncio has native support for context variables"; ``concurrent.futures`` copies nothing), so the actor a
job or a tick bound would be gone in each partition's thread and every enqueue would be refused
``actor_not_set`` (chapter 13 INTERFACE section 7). No database here: the queue records the actor each
write would bind."""

from __future__ import annotations

from typing import Any

from _fake_object_store import FakeObjectStore

from src.db.session import Actor, current_actor, system_actor
from src.services.curation.bulk_ingest.s3_listing import scan_s3
from src.services.curation.bulk_ingest.source_queue import SourceQueue
from tests._fake_args import fake_as


class _RecordingQueue:
    """A source queue that keeps, per write, the actor the transaction would bind."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.actors: list[Actor | None] = []

    def meta_get(self, name: str, default: Any = None) -> Any:
        return self.meta.get(name, default)

    def meta_set(self, name: str, value: Any) -> None:
        self.actors.append(current_actor())
        self.meta[name] = value

    def enqueue(self, entries: Any) -> tuple[int, int]:
        self.actors.append(current_actor())
        return len(list(entries)), 0


def test_every_write_of_a_scan_binds_the_actor_that_started_it() -> None:
    store = FakeObjectStore()
    for d in range(3):
        for i in range(4):
            store.put('b', f'p/d{d}/{i}.jpg', b'x%d%d' % (d, i), modified=1_700_000_000.0)
    queue = _RecordingQueue()
    with system_actor('scan test') as actor:
        scan_s3(
            store,
            fake_as(SourceQueue, queue),
            bucket='b',
            prefix='p/',
            extensions=('.jpg',),
            workers=3,
        )
    assert len(queue.actors) > 3  # the root, then pages written from the partition threads
    assert set(queue.actors) == {actor}
