"""The maintenance probe: a write and a read every 100 ms through the front while a restore runs (lane EK11).

Each tick asks ``GET /curation/maintenance`` (an allowed route at every level), sends a ``POST`` that would be a
write (a dry-run trash of one photo: harmless when it is let through), sends a ``GET`` of a route no maintenance
level allows, and asks the level again. A tick counts against the product only when both level reads were inside
a maintenance, so the instant a level changes never decides a verdict.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import API_PREFIX
from scripts.bench.backup_eval_rows import wire


if TYPE_CHECKING:
    from collections.abc import Sequence

TICK_SECONDS = 0.1
CALL_TIMEOUT = 2.0
HTTP_OK = 200
HTTP_UNAVAILABLE = 503
NOT_ANSWERED = 0
IN_MAINTENANCE = (wire.LEVEL_READ_ONLY, wire.LEVEL_OFFLINE)
JOIN_SECONDS = 5.0


@dataclass(frozen=True)
class Tick:
    level_before: str
    write_status: int
    write_error: str | None
    read_status: int
    level_after: str


@dataclass
class Probe:
    """The thread: ``start()`` before the restore is asked for, ``stop()`` once it is over."""

    base_url: str
    project: str
    image_id: str
    transport: httpx.BaseTransport | None = None
    headers: dict[str, str] | None = None
    ticks: list[Tick] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name='backup-eval-probe', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(JOIN_SECONDS)

    def _loop(self) -> None:
        with httpx.Client(
            base_url=self.base_url,
            timeout=CALL_TIMEOUT,
            transport=self.transport,
            headers=self.headers,
        ) as client:
            while not self._stop.is_set():
                self.ticks.append(self._tick(client))
                self._stop.wait(TICK_SECONDS)

    def _level(self, client: httpx.Client) -> str:
        try:
            body = client.get(f'{API_PREFIX}{wire.MAINTENANCE}')
            return (
                str(body.json().get(wire.LEVEL, 'unknown'))
                if body.status_code == HTTP_OK
                else 'unknown'
            )
        except (httpx.HTTPError, ValueError):
            return 'unknown'

    def _tick(self, client: httpx.Client) -> Tick:
        prefix = f'{API_PREFIX}/projects/{self.project}'
        before = self._level(client)
        write_status, write_error = NOT_ANSWERED, None
        try:
            r = client.post(
                f'{prefix}/library/photos/trash',
                json={'selection': {'image_ids': [self.image_id]}, 'dry_run': True},
            )
            write_status = r.status_code
            write_error = _error_of(r)
        except httpx.HTTPError:
            pass
        read_status = NOT_ANSWERED
        with contextlib.suppress(httpx.HTTPError):
            read_status = client.get(f'{prefix}/library/albums', params={'limit': 1}).status_code
        return Tick(before, write_status, write_error, read_status, self._level(client))


def _error_of(response: httpx.Response) -> str | None:
    try:
        body: Any = response.json()
    except ValueError:
        return None
    return str(body.get('error')) if isinstance(body, dict) and body.get('error') else None


def judge(ticks: Sequence[Tick]) -> dict[str, Any]:
    """Counts the rollback row scores.

    ``checked_write`` are the ticks inside a maintenance on both reads that got an answer; ``writes_accepted`` those
    whose write was not the maintenance 503. ``checked_offline`` are the ticks offline on both reads; ``served``
    those whose read of a route no level allows was answered by anything but a 503.
    """
    inside = [
        t for t in ticks if t.level_before in IN_MAINTENANCE and t.level_after in IN_MAINTENANCE
    ]
    checked_write = [t for t in inside if t.write_status != NOT_ANSWERED]
    accepted = [
        t
        for t in checked_write
        if not (t.write_status == HTTP_UNAVAILABLE and t.write_error == wire.MAINTENANCE_ERROR)
    ]
    offline = [
        t
        for t in inside
        if t.level_before == wire.LEVEL_OFFLINE == t.level_after and t.read_status != NOT_ANSWERED
    ]
    served = [t for t in offline if t.read_status != HTTP_UNAVAILABLE]
    seen = {t.level_before for t in ticks} | {t.level_after for t in ticks}
    return {
        'checked_write': len(checked_write),
        'writes_accepted': len(accepted),
        'checked_offline': len(offline),
        'served': len(served),
        'levels_seen': len({wire.LEVEL_READ_ONLY, wire.LEVEL_OFFLINE} & seen),
    }
