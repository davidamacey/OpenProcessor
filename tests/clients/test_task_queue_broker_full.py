"""A full broker refuses an enqueue loudly (the home layout's small Valkey, ``noeviction``).

``docker-compose.yml`` runs Valkey with ``--maxmemory-policy noeviction`` and the home footprint lowers
``--maxmemory`` to 128 MB on ``tiny``. With ``noeviction`` the server answers a write command with
``-OOM command not allowed when used memory > 'maxmemory'`` once the limit is reached; it never drops a
queued message (Redis docs, "Key eviction": https://redis.io/docs/latest/develop/reference/eviction/,
which Valkey keeps). The producer must turn that answer into ``QueueUnavailableError`` (the job service then
fails the row and answers 503 ``queue_unavailable``), never a silent loss and never an ignored error.

The server below is a few lines of RESP over a real socket, so the real redis client and kombu's Redis
transport meet a real refusal; no Valkey runs.
"""

from __future__ import annotations

import socketserver
import threading
from typing import TYPE_CHECKING

import pytest

from src.clients import task_queue
from src.clients.task_queue import QueueUnavailableError, enqueue


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

OOM = b"-OOM command not allowed when used memory > 'maxmemory'.\r\n"
# Commands a server over its limit refuses (Redis flags them `denyoom`); everything else is answered.
WRITES = {b'LPUSH', b'RPUSH', b'SADD', b'SET', b'ZADD', b'HSET', b'XADD', b'MULTI', b'EXEC'}
ARRAY_REPLIES = {b'SMEMBERS', b'LRANGE', b'KEYS', b'ZRANGE', b'ZRANGEBYSCORE', b'SCAN'}


class _FullBroker(socketserver.StreamRequestHandler):
    def _command(self) -> list[bytes] | None:
        head = self.rfile.readline()
        if not head:
            return None
        parts = []
        for _ in range(int(head[1:])):
            size = int(self.rfile.readline()[1:])
            parts.append(self.rfile.read(size + 2)[:-2])
        return parts

    def handle(self) -> None:
        while (command := self._command()) is not None:
            name = command[0].upper()
            if name == b'HELLO':
                self.wfile.write(
                    b'%3\r\n$6\r\nserver\r\n$6\r\nvalkey\r\n$7\r\nversion\r\n$5\r\n9.2.1\r\n$5\r\nproto\r\n:3\r\n'
                )
            elif name in WRITES:
                self.wfile.write(OOM)
            elif name in ARRAY_REPLIES:
                self.wfile.write(b'*0\r\n')
            elif name == b'PUBLISH' or name in {b'LLEN', b'EXISTS', b'DEL'}:
                self.wfile.write(b':0\r\n')
            else:
                self.wfile.write(b'+OK\r\n')


@pytest.fixture
def full_broker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    server = socketserver.ThreadingTCPServer(('127.0.0.1', 0), _FullBroker)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    password = tmp_path / 'pw'
    password.write_text('x\n')
    url = f'redis://127.0.0.1:{server.server_address[1]}/0'
    monkeypatch.setenv('OP_QUEUE_URL', url)
    monkeypatch.setenv('OP_QUEUE_PASSWORD_FILE', str(password))
    task_queue.producer_app.cache_clear()
    yield url
    task_queue.producer_app.cache_clear()
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_a_full_noeviction_broker_fails_the_enqueue_loudly(full_broker: str) -> None:
    with pytest.raises(QueueUnavailableError) as raised:
        enqueue('op.infra.noop', job_id='job-full')
    assert 'maxmemory' in str(raised.value), 'the refusal names what the broker said'
