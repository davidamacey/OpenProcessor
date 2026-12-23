"""The class registry against the harness PostgreSQL, which serialises writers on the registry row.

The harness runs the API with one worker (some cancel endpoints and the SSE hub keep in-process
state), so the cross-process race runs at the store level: 8 spawned processes call ``add_class``
with distinct names and then ``ensure_class`` with one shared name, straight against the
harness database. PostgreSQL is not published to the host, so the race runs inside the ``api``
container (``docker compose exec``), which has the database settings and secrets of the stack; the
test reads the result back from that run. A writer that waits over the application role's 2 s ``lock_timeout``
(``src/db/roles.py``) is refused, which the API answers as 503 ``database_busy`` for the client to retry; the
racers retry that one refusal as such a client does, and any other error fails the race. Then one HTTP sequence checks the routes read the same
registry. Both work on a project of the module's own, so no other test shares the registry row.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from tests.live._compose import compose
from tests.live._ingest_support import IngestProject, ingest_project


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

REPEATS = 5
PROCESSES = 8

# Runs in the api container. A spawned child re-imports __main__ from its file, so the script is
# written to /tmp first; the worker is a module next to it for the same reason.
_RACE = r'''
import asyncio, json, multiprocessing as mp, pathlib, sys, tempfile

WORKER = """
import asyncio, random, time
from sqlalchemy.exc import OperationalError
from src.services.classes.registry import registry_for
from src.services.projects.script_binding import bind_script_actor

LOCK_NOT_AVAILABLE = '55P03'
RETRY_FOR_S = 90  # under the parent's 120 s join


async def through_busy(write, deadline):
    while True:
        try:
            return await write()
        except OperationalError as exc:
            busy = getattr(exc.orig, 'sqlstate', None) == LOCK_NOT_AVAILABLE
            if not busy or time.monotonic() >= deadline:
                raise
        await asyncio.sleep(random.uniform(0.1, 0.5))


def work(slug, prefix, number, barrier):
    bind_script_actor('live harness: class registry race')

    async def run():
        store = registry_for(slug)
        barrier.wait()
        deadline = time.monotonic() + RETRY_FOR_S
        await through_busy(lambda: store.add_class(f'{prefix}_{number}'), deadline)
        await through_busy(lambda: store.ensure_class(f'{prefix}_shared'), deadline)

    asyncio.run(run())
"""


async def snapshot(slug):
    from src.services.classes.registry import registry_for

    return await registry_for(slug).snapshot()


if __name__ == '__main__':
    slug, prefix, processes = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tmp = pathlib.Path(tempfile.mkdtemp())
    (tmp / 'race_worker.py').write_text(WORKER)
    sys.path.insert(0, str(tmp))
    import race_worker
    from src.services.projects.script_binding import bind_script_actor

    bind_script_actor('live harness: read the class registry after the race')
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(processes)
    procs = [
        ctx.Process(target=race_worker.work, args=(slug, prefix, i, barrier))
        for i in range(processes)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
    doc = asyncio.run(snapshot(slug))
    print(json.dumps({
        'exitcodes': [p.exitcode for p in procs],
        'classes': [[c.class_id, c.class_name] for c in doc.classes],
    }))
'''


@pytest.fixture(scope='module')
def project(api: Any) -> Iterator[IngestProject]:
    with ingest_project(api, 'classrace') as made:
        yield made


def _race(slug: str, prefix: str) -> dict[str, Any]:
    proc = compose(
        'exec', '-T', 'api', 'sh', '-c', 'cat > /tmp/race.py && PYTHONPATH=/app python /tmp/race.py "$0" "$1" "$2"',
        slug, prefix, str(PROCESSES),
        stdin=_RACE, check=False, timeout=240,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-2000:]
    return {**json.loads(proc.stdout.strip().splitlines()[-1]), 'stderr': proc.stderr[-4000:]}


@pytest.mark.parametrize('repeat', range(REPEATS))
def test_eight_processes_add_eight_distinct_classes_and_one_shared(
    project: IngestProject, repeat: int
) -> None:
    prefix = f'live_race_{uuid.uuid4().hex[:8]}'

    result = _race(project.slug, prefix)

    assert result['exitcodes'] == [0] * PROCESSES, result['stderr']
    classes = result['classes']
    mine = [cid for cid, name in classes if name.startswith(prefix)]
    assert len(mine) == PROCESSES + 1, classes
    assert len(set(mine)) == PROCESSES + 1
    assert len({cid for cid, _ in classes}) == len(classes), 'an id was handed out twice'


def test_the_routes_read_and_write_the_same_registry(api: Any, project: IngestProject) -> None:
    name = f'live_doc_probe_{uuid.uuid4().hex[:8]}'
    created = api.post(f'{project.prefix}/classes', json={'name': name, 'group': 'harness'})
    assert created.status_code == 201, created.text
    class_id = created.json()['class_id']

    updated = api.put(f'{project.prefix}/classes/{class_id}', json={'group': 'moved'})
    assert updated.status_code == 200, updated.text
    listed = {c['class_id']: c for c in api.get(f'{project.prefix}/classes').json()['classes']}
    assert listed[class_id]['group'] == 'moved'
    assert listed[class_id]['class_name'] == name
