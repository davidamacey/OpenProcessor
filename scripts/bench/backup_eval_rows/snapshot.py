"""What the kit records of a library before and after a backup, and how two records are compared (lane EK11).

A record holds the exact row count of every table, an order-free content hash of each group of the person's
tables, an order-free hash of each summary view's folded totals (the compactor moves the rows, not the totals), and
the SHA-256 of every stored original (plus which of those files a database row names). All three are read inside the project with ``compose exec``
(``psql`` as the superuser, ``sha256sum`` in the API container), never through the product, so a product bug
cannot hide itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.bench.backup_eval_rows import wire
from scripts.bench.backup_eval_rows.stack import StackError
from src.db import roles, vector_ddl
from src.db.models.accounts import AuditEvent, AuthFlow
from src.db.repos.backup_accounts import RESTORE_AUDIT_KIND
from src.db.repos.sum_cluster_sql import CARD_TABLE, CLUSTER_SUMMARIES, PARTITION_COLUMNS
from src.db.repos.sum_compact import SPECS


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from scripts.bench.backup_eval_rows.stack import Stack

# The person's tables, by the group the chapter file names. Albums and people are both ``entities`` of a kind
# (src/db/models/gallery.py ENTITY_KINDS); the others are one table each.
PERSON_GROUPS: dict[str, tuple[str, str]] = {
    'claims': ('claims', ''),
    'albums': ('entities', "kind = 'album'"),
    'people': ('entities', "kind = 'person'"),
    'exclusions': ('exclusion_rules', ''),
    'config_documents': ('config_documents', ''),
    'training_runs': ('training_runs', ''),
}
# Tables the restore machinery writes itself (INTERFACE section 6, "Restore": step 6 truncates ``events``, step 8
# adds the reconciled rows of ``backup_runs``, step 11 starts the health report jobs, whose attempts land in
# ``job_attempts``, and the workers that come back register again in ``worker_capabilities``) or that hold runtime
# state a running job owns: ``gpu_reservations`` is the lease a job holds (``ON DELETE CASCADE`` on the job), deleted
# when the job ends, and the restore's quiesce and the step-6 ``lose_expired`` sweep end the training run. Never part
# of a count compare.
RESTORE_WRITES = (
    'backup_runs',
    'events',
    'gpu_reservations',
    'job_attempts',
    'jobs',
    'worker_capabilities',
)
# The summaries the periodic compactor folds: ``sum_deltas``, every base table of ``sum_compact.SPECS`` and of the
# cluster family (``sum_cluster_sql.CLUSTER_SUMMARIES``). Folding moves their ROW COUNTS while the summed values
# stay equal, so the count compare skips them and the folded totals (``take_folded``) are compared instead. The
# cluster card is no fold but a roll-up of the cluster base rows alone (not the pending deltas) that each
# compactor batch rewrites for the clusters it touched, so its content and its row count depend on when the last
# batch ran; the totals it rolls up are the four cluster views' folded hashes.
COMPACTED = (
    'sum_deltas',
    *(spec.table for spec in SPECS),
    *(summary.table for summary in CLUSTER_SUMMARIES),
    CARD_TABLE,
)
# What the account restore writes on purpose (``src/services/backup/restore_accounts.py``, module docstring):
# ``copy_live_security_state`` empties the sign-in flows (``clear_auth_flows``) and ``end_sessions`` appends one
# ``session_revoked`` audit row when a session existed (``append_restore_audit``). Left out of the plain count compare, and checked by
# ``account_restore_differences`` instead, so the ignore cannot hide a real change.
ACCOUNT_RESTORE_WRITES = (AuthFlow.__tablename__, AuditEvent.__tablename__)
AUTH_FLOWS_AFTER_RESTORE = 0
RESTORE_AUDIT_KINDS = (RESTORE_AUDIT_KIND,)
MAX_AUDIT_ROWS_BY_RESTORE = 1  # ``end_sessions`` appends its row only when a session existed
NEWEST_AUDIT_KINDS_SQL = (
    f'SELECT kind FROM {AuditEvent.__tablename__} ORDER BY id DESC LIMIT '  # nosec B608  a constant table name
    '{count}'
)
COUNT_IGNORE = (*RESTORE_WRITES, *COMPACTED, *ACCOUNT_RESTORE_WRITES)
# Every schema the app owns, from the app's own definitions: ``public`` plus the vector and the text schema.
APP_SCHEMAS = ('public', vector_ddl.SCHEMA, roles.TEXT_SCHEMA)
TABLES_SQL = (
    'SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema IN ('  # nosec B608  schema names are the app's own constants
    + ', '.join(f"'{name}'" for name in APP_SCHEMAS)
    + ") AND table_type = 'BASE TABLE' ORDER BY 1, 2"
)
# Columns that change legitimately across a restore: identity counters, every time type, and the transaction ids
# the restore settles (INTERFACE fact 4).
VOLATILE_COLUMNS_SQL = (
    "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = '{table}' "
    "AND (is_identity = 'YES' OR data_type IN ('timestamp with time zone', 'timestamp without time zone', 'date', "
    "'time with time zone', 'time without time zone') OR udt_name = 'xid8') ORDER BY 1"
)
# A library that never stored an original has no ``projects`` folder: that is no originals, not an error.
ORIGINALS_FIND = (
    'if [ -d {root}/projects ]; then '
    'find {root}/projects -path "*/originals/*" -type f -exec sha256sum {{}} +; fi'
)
# The originals a row names: the same keys the backup's manifest counts (``backup_runs.ORIGINALS_SQL``). A file on disk
# that no row names is an orphan (a rolled-back upload's leftover), which no backup promises to carry.
NAMED_ORIGINALS_SQL = (
    "SELECT storage_key FROM photos WHERE storage_key ~ '^store/projects/[0-9]+/originals/'"
)
HASH_TIMEOUT = 1800.0
SHA256_HEX_LENGTH = 64


@dataclass(frozen=True)
class FoldedView:
    """A summary ``_now`` view as the kit folds it: the columns that name a total and the columns summed."""

    view: str
    groups: tuple[str, ...]
    measures: tuple[str, ...]


FOLDED_VIEWS = (
    *(FoldedView(spec.view, ('project_id', *spec.keys), spec.measures) for spec in SPECS),
    *(FoldedView(c.view, (*PARTITION_COLUMNS, *c.keys), c.measures) for c in CLUSTER_SUMMARIES),
)


@dataclass(frozen=True)
class Record:
    counts: Mapping[str, int]
    person_hashes: Mapping[str, str]
    folded: Mapping[str, str]
    """An order-free hash of each summary view's folded totals, by view name."""
    originals: Mapping[str, str]
    named: frozenset[str]
    """File names of the originals a database row names (the ones the manifest counts)."""

    @property
    def orphans(self) -> list[str]:
        """Originals on disk that no row names: information for the report, never a difference."""
        return sorted(set(self.originals) - self.named)


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def table_key(schema: str, table: str) -> str:
    """The name a table has in the backup manifest's row counts: bare in ``public``, else ``schema.table``."""
    return table if schema == 'public' else f'{schema}.{table}'


def count_sql(tables: Iterable[tuple[str, str]]) -> str:
    return ' UNION ALL '.join(
        f"SELECT '{table_key(s, t)}', count(*) FROM {quote_ident(s)}.{quote_ident(t)}"  # nosec B608  names come from information_schema, quoted
        for s, t in tables
    )


def order_free_hash(row_hashes: str) -> str:
    """One md5 over the per-row hashes (``h``) that the ``SELECT`` ``row_hashes`` yields, sorted first."""
    return (
        "SELECT coalesce(md5(string_agg(h, '' ORDER BY h)), md5('')) FROM ("  # nosec B608  callers quote every name
        f'{row_hashes}) s'
    )


def hash_sql(table: str, where: str, volatile: Iterable[str]) -> str:
    """One md5 over the rows of ``table`` (``where`` kept) with the volatile columns taken out.

    Each row is hashed on its own as canonical JSON (``jsonb`` sorts its keys), then the row hashes are sorted and
    hashed, so the answer does not depend on row order or on any identity value.
    """
    drop = ', '.join(f"'{c}'" for c in volatile)
    minus = f' - ARRAY[{drop}]::text[]' if drop else ''
    clause = f' WHERE {where}' if where else ''
    return order_free_hash(
        f'SELECT md5((to_jsonb(t){minus})::text) AS h FROM {quote_ident(table)} t{clause}'  # nosec B608  table quoted, rest constant
    )


def folded_sql(folded: FoldedView) -> str:
    """The order-free hash of ``folded``'s view with base rows and pending deltas summed into their keys.

    The view is a ``UNION ALL`` of the base table and the delta rows, so its raw rows move when the compactor
    folds. Grouping by the key columns and summing the measures gives the totals a reader sees, which compaction
    leaves equal; a key whose measures all sum to 0 is the same as no row. The columns left out of ``measures``
    (the cluster summary's ``max_updated_live``, a time, and ``conf_sum_live``, a float sum whose last bit depends
    on the order of the additions) are not part of the hash; the views carry no other time or identity column.
    """
    groups = ', '.join(quote_ident(c) for c in folded.groups)
    sums = ', '.join(f'sum({quote_ident(m)})::bigint AS {quote_ident(m)}' for m in folded.measures)
    live = ' OR '.join(f'sum({quote_ident(m)}) <> 0' for m in folded.measures)
    return order_free_hash(
        'SELECT md5(to_jsonb(f)::text) AS h FROM '  # nosec B608  names come from the product's constants, quoted
        f'(SELECT {groups}, {sums} FROM {quote_ident(folded.view)} GROUP BY {groups} HAVING {live}) f'
    )


def parse_sha256sum(output: str) -> dict[str, str]:
    """``{file name: sha256}`` from ``sha256sum`` output (``<hex>  <path>``); a line that is not that raises."""
    found: dict[str, str] = {}
    for line in output.splitlines():
        digest, _, path = line.partition('  ')
        if len(digest) != SHA256_HEX_LENGTH or not path:
            raise StackError(f'not a sha256sum line: {line[:120]!r}')
        found[path.rsplit('/', 1)[-1]] = digest
    return found


def take_counts(stack: Stack) -> dict[str, int]:
    """The exact row count of every table of every schema the app owns, keyed as the manifest keys them."""
    tables = [(row[0], row[1]) for row in stack.psql(TABLES_SQL)]
    return {t: int(n) for t, n in stack.psql(count_sql(tables))}


def take_folded(stack: Stack) -> dict[str, str]:
    """The folded-totals hash of every summary view, keyed by view name."""
    return {v.view: stack.psql(folded_sql(v))[0][0] for v in FOLDED_VIEWS}


def take(stack: Stack, store_root: str = wire.STORE_ROOT_IN_STACK) -> Record:
    """Read the library's record: every table's count, the person's hashes, every original's SHA-256."""
    counts = take_counts(stack)
    hashes = {}
    for group, (table, where) in PERSON_GROUPS.items():
        volatile = [r[0] for r in stack.psql(VOLATILE_COLUMNS_SQL.format(table=table))]
        hashes[group] = stack.psql(hash_sql(table, where, volatile))[0][0]
    out = stack.exec(
        wire.API_SERVICE, 'sh', '-c', ORIGINALS_FIND.format(root=store_root), timeout=HASH_TIMEOUT
    )
    named = frozenset(row[0].rsplit('/', 1)[-1] for row in stack.psql(NAMED_ORIGINALS_SQL))
    return Record(counts, hashes, take_folded(stack), parse_sha256sum(out.stdout), named)


def original_differences(before: Record, after: Record) -> list[str]:
    """The originals a row named before the backup whose hash is not the same afterwards (a missing file counts)."""
    return sorted(k for k in before.named if before.originals.get(k) != after.originals.get(k))


def differences(
    want: Mapping[str, Any], got: Mapping[str, Any], ignore: Iterable[str] = ()
) -> list[str]:
    """The keys (outside ``ignore``) where ``want`` and ``got`` differ, including a key only one side holds."""
    skip = set(ignore)
    return sorted(k for k in (set(want) | set(got)) - skip if want.get(k) != got.get(k))


def account_restore_differences(
    stack: Stack, manifest: Mapping[str, int], after: Mapping[str, int]
) -> list[str]:
    """The account tables whose state after a restore is not what the account restore documents.

    No sign-in flow is left. The audit log grew by at most ``MAX_AUDIT_ROWS_BY_RESTORE`` rows over the manifest and
    every row it grew by (read from the newest rows) is of a kind the account restore writes.
    """
    flows, audit = ACCOUNT_RESTORE_WRITES
    wrong = []
    if after.get(flows) != AUTH_FLOWS_AFTER_RESTORE:
        wrong.append(flows)
    if audit not in manifest or audit not in after:
        wrong.append(audit)
        return wrong
    grew = after[audit] - manifest[audit]
    if not 0 <= grew <= MAX_AUDIT_ROWS_BY_RESTORE or any(
        kind not in RESTORE_AUDIT_KINDS for kind in newest_audit_kinds(stack, grew)
    ):
        wrong.append(audit)
    return wrong


def newest_audit_kinds(stack: Stack, count: int) -> list[str]:
    """The kinds of the ``count`` newest audit rows (the highest ids: the identity only moves forward)."""
    if count <= 0:
        return []
    rows = stack.psql(NEWEST_AUDIT_KINDS_SQL.format(count=int(count)))
    return [row[0] for row in rows]


def manifest_counts(stack: Stack) -> dict[str, int]:
    """The row counts the newest succeeded backup run's manifest names (``backup_runs.manifest``, INTERFACE section 3)."""
    rows = stack.psql(
        "SELECT manifest::text FROM backup_runs WHERE kind = 'backup' AND status = 'succeeded' "
        'AND manifest IS NOT NULL ORDER BY run_key DESC LIMIT 1'
    )
    if not rows:
        raise StackError('no succeeded backup run holds a manifest')
    counts = json.loads(rows[0][0]).get(wire.MANIFEST_ROW_COUNTS)
    if not isinstance(counts, dict) or not counts:
        raise StackError(f'the manifest has no {wire.MANIFEST_ROW_COUNTS!r} table counts')
    return {t: int(n) for t, n in counts.items()}
