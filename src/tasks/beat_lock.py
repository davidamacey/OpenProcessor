"""One beat per database (D-60): the session advisory lock ``BEAT`` on a direct connection.

Celery requires that "only a single scheduler is running for a schedule at a time"
(https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html). A ``beat_init`` receiver takes
``pg_try_advisory_lock(BEAT, hashtext(<live name>))`` on the cluster's ``postgres`` database; when it
is held beat exits with code 3. The lock is not on the live database: a restore closes that one to
connections, ends its sessions and renames it (chapter 11), and beat must outlive that, because its
tick ``backup_maintenance`` is what sends a stalled restore on. The live database's name is the lock's
object, so two installs on one server each keep their own beat. The connection stays open
for beat's life and a watcher thread probes it, so a lost connection ends beat (compose restarts it)
and the server frees the lock when the session dies. The connection sets libpq TCP keepalives and a
user timeout (``src.db.engine.direct_conninfo(..., keepalives=True)``), so a half-open connection fails
within about 30 s instead of holding the lock for the kernel's default retransmission time
(https://www.postgresql.org/docs/current/libpq-connect.html#LIBPQ-PARAMKEYWORDS). A session lock
needs one session that never meets a transaction pooler (which would hand the session to another
client): the connection is direct, and it is held, not pooled.

Nothing here runs at import: the database layer and the settings load when beat starts.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import TYPE_CHECKING, Any

from src.config.advisory_locks import BEAT
from src.config.database import MAINTENANCE_DATABASE


if TYPE_CHECKING:
    from collections.abc import Callable

    import psycopg

    from src.config.database import DatabaseSettings

EXIT_CODE = 3
PROBE_INTERVAL_S = 10.0


class BeatAlreadyRunningError(RuntimeError):
    """Another beat holds the lock of this database."""


def conninfo(settings: DatabaseSettings) -> str:
    from src.db.engine import direct_conninfo

    return direct_conninfo(
        settings, 'app', MAINTENANCE_DATABASE, f'op-beat-{os.getpid()}', keepalives=True
    )


def acquire(settings: DatabaseSettings) -> psycopg.Connection[Any]:
    """Take the beat lock on a new direct connection and return it; the caller keeps it open."""
    from src.db.engine import connect_autocommit
    from src.db.repos import beat_lock as beat_lock_repo

    conn = connect_autocommit(conninfo(settings))
    try:
        held = beat_lock_repo.try_lock(conn, BEAT, settings.name)
    except BaseException:
        conn.close()
        raise
    if not held:
        conn.close()
        raise BeatAlreadyRunningError('another beat holds the beat lock')
    return conn


def check_alive(conn: psycopg.Connection[Any], *, on_lost: Callable[[], None]) -> None:
    """One probe of the lock connection; ``on_lost`` runs when it no longer answers."""
    import psycopg

    from src.db.repos import beat_lock as beat_lock_repo

    try:
        beat_lock_repo.probe(conn)
    except psycopg.Error:
        on_lost()


def _lost() -> None:
    sys.stderr.write('beat_lock_connection_lost: beat exits so the lock is released\n')
    sys.stderr.flush()
    os._exit(1)  # a watcher thread cannot raise SystemExit in the main thread


def _watch(conn: psycopg.Connection[Any], stop: threading.Event) -> None:
    while not stop.wait(PROBE_INTERVAL_S):
        check_alive(conn, on_lost=_lost)


def hold_single_beat(**_: Any) -> None:
    """``beat_init`` receiver: hold the lock for the life of the process, or exit with code 3."""
    from src.config.database import DatabaseSettings

    try:
        conn = acquire(DatabaseSettings.from_env())
    except BeatAlreadyRunningError:
        sys.stderr.write('beat_already_running: another beat holds the lock; exiting\n')
        sys.stderr.flush()
        raise SystemExit(EXIT_CODE) from None
    threading.Thread(
        target=_watch, args=(conn, threading.Event()), name='beat-lock-watch', daemon=True
    ).start()
