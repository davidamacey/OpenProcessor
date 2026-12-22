"""The manifest of a backup run: what the dump holds, read under the dump's own exported snapshot.

A dump is consistent with the files it names only if both are read at one moment. The run copies the files, then
one ``REPEATABLE READ`` transaction exports its snapshot (``pg_export_snapshot()``, PostgreSQL 18 "snapshot
synchronization functions": the snapshot is importable only until that transaction ends) and reads the exact row
count of every table and the count, bytes and a SHA-256 over the sorted keys of the uploaded originals of each
project. ``pg_dump --snapshot=<id>`` then dumps exactly what the manifest counted (PostgreSQL 18 ``pg_dump``). The
transaction stays open, kept busy by the caller, until the run's last file pass is done, and answers there which
unreadable files the manifest names.

The connection is the owner role, the one ``pg_dump`` uses: it bypasses row-level security, so the counts are of
the rows the dump holds. All calls are blocking: the run makes them from a worker thread.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.db import engine as db_engine
from src.db.repos import backup_runs as repo
from src.domain import backup_policy as policy


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from sqlalchemy.engine import Connection

    from src.services.backup.sources import SourcePlan

MANIFEST_FORMAT: Final = 1
MANIFEST_FILE: Final = 'manifest.json'
MANIFEST_FOLDER: Final = 'manifest'
"""The folder of the job's scratch that holds the manifest: only a run's last file pass carries it."""
APPLICATION_NAME: Final = 'op-backup-snapshot'


@dataclass(frozen=True)
class SnapshotFacts:
    """What one exported snapshot holds."""

    server_version: str
    database_size_bytes: int
    schema_revision: str | None
    row_counts: dict[str, int]
    originals: dict[str, dict[str, Any]]
    """Project id to ``{count, bytes, keys_sha256}`` of its uploaded originals."""


class SnapshotExport:
    """An open ``REPEATABLE READ`` transaction that has exported its snapshot and read the manifest's facts.

    Use :meth:`open`, then :attr:`snapshot_id` for ``pg_dump``, :meth:`ping` while a child runs, :meth:`named_keys`
    after the last file pass, and :meth:`close`.
    """

    def __init__(self) -> None:
        self._stack = contextlib.ExitStack()
        self._conn: Connection | None = None
        self._snapshot_id: str | None = None
        self._facts: SnapshotFacts | None = None

    def open(self) -> None:
        """Begin the transaction, export its snapshot and read the facts under it."""
        conn = self._stack.enter_context(
            db_engine.one_off_connection('owner', application_name=APPLICATION_NAME)
        )
        try:
            conn.execution_options(isolation_level='REPEATABLE READ', postgresql_readonly=True)
            self._snapshot_id = repo.export_snapshot(conn)
            meta = repo.read_meta(conn)
            self._facts = SnapshotFacts(
                server_version=meta.server_version,
                database_size_bytes=meta.size_bytes,
                schema_revision=meta.revision,
                row_counts=repo.read_row_counts(conn),
                originals={
                    str(o.project_id): {
                        'count': o.count,
                        'bytes': o.size_bytes,
                        'keys_sha256': o.keys_sha256,
                    }
                    for o in repo.read_originals(conn)
                },
            )
        except BaseException:
            self._stack.close()
            raise
        self._conn = conn

    @property
    def snapshot_id(self) -> str:
        if self._snapshot_id is None:
            raise RuntimeError('the snapshot is not open')
        return self._snapshot_id

    @property
    def facts(self) -> SnapshotFacts:
        if self._facts is None:
            raise RuntimeError('the snapshot is not open')
        return self._facts

    def ping(self) -> None:
        """A statement that keeps the transaction busy, so no idle timeout or pooler ends it."""
        if self._conn is not None:
            repo.ping(self._conn)

    def named_keys(self, keys: Sequence[str]) -> set[str]:
        """Which of these storage keys a photo holds in the exported snapshot: the keys the manifest names."""
        if self._conn is None or not keys:
            return set()
        return repo.keys_held_in(self._conn, keys)

    def close(self) -> None:
        """End the transaction (the snapshot stops being importable) and the connection."""
        self._conn = None
        self._stack.close()


def build_manifest(
    *,
    run_id: str,
    target_name: str,
    created_at: dt.datetime,
    facts: SnapshotFacts,
    plan: SourcePlan,
    promoted_models: Sequence[str],
    db_snapshot: str,
    files_snapshots: Sequence[str],
    unreadable: Sequence[str],
    bytes_total: int,
) -> dict[str, Any]:
    """The manifest document: what the run holds, in a shape a repository read alone can follow."""
    return {
        'format': MANIFEST_FORMAT,
        'run_id': run_id,
        'target': target_name,
        'created_at': created_at.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'schema_revision': facts.schema_revision,
        'server_version': facts.server_version,
        'database_size_bytes': facts.database_size_bytes,
        'row_counts': facts.row_counts,
        'excluded_table_data': list(policy.EXCLUDE_TABLE_DATA),
        'originals': facts.originals,
        'promoted_models': list(promoted_models),
        'included_paths': [str(p) for p in (*plan.folders, *plan.files)],
        'not_included': list(plan.not_included),
        'snapshots': {'db_snapshot': db_snapshot, 'files_snapshots': list(files_snapshots)},
        'unreadable': list(unreadable),
        'bytes_total': bytes_total,
    }


def manifest_bytes(document: dict[str, Any]) -> bytes:
    """The document as the ``manifest.json`` written into the run's last file pass."""
    return (json.dumps(document, indent=2, sort_keys=True) + '\n').encode('utf-8')
