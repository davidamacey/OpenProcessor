"""What the kit records of a library before and after a backup, and how two records are compared (lane EK11).

A record holds the exact row count of every table, an order-free content hash of each group of the person's
tables, and the SHA-256 of every stored original. All three are read inside the project with ``compose exec``
(``psql`` as the superuser, ``sha256sum`` in the API container), never through the product, so a product bug
cannot hide itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from scripts.bench.backup_eval_rows import wire
from scripts.bench.backup_eval_rows.stack import StackError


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
# adds the reconciled rows of ``backup_runs``, step 11 starts the health report jobs): never part of a count compare.
RESTORE_WRITES = ('backup_runs', 'events', 'jobs')
TABLES_SQL = (
    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' "
    "AND table_type = 'BASE TABLE' ORDER BY 1"
)
# Columns that change legitimately across a restore: identity counters, every time type, and the transaction ids
# the restore settles (INTERFACE fact 4).
VOLATILE_COLUMNS_SQL = (
    "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' AND table_name = '{table}' "
    "AND (is_identity = 'YES' OR data_type IN ('timestamp with time zone', 'timestamp without time zone', 'date', "
    "'time with time zone', 'time without time zone') OR udt_name = 'xid8') ORDER BY 1"
)
ORIGINALS_FIND = 'find {root}/projects -path "*/originals/*" -type f -exec sha256sum {{}} +'
HASH_TIMEOUT = 1800.0
SHA256_HEX_LENGTH = 64


@dataclass(frozen=True)
class Record:
    counts: Mapping[str, int]
    person_hashes: Mapping[str, str]
    originals: Mapping[str, str]


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def count_sql(tables: Iterable[str]) -> str:
    return ' UNION ALL '.join(
        f"SELECT '{t}', count(*) FROM {quote_ident(t)}"  # nosec B608  names come from information_schema, quoted
        for t in tables
    )


def hash_sql(table: str, where: str, volatile: Iterable[str]) -> str:
    """One md5 over the rows of ``table`` (``where`` kept) with the volatile columns taken out.

    Each row is hashed on its own as canonical JSON (``jsonb`` sorts its keys), then the row hashes are sorted and
    hashed, so the answer does not depend on row order or on any identity value.
    """
    drop = ', '.join(f"'{c}'" for c in volatile)
    minus = f' - ARRAY[{drop}]::text[]' if drop else ''
    clause = f' WHERE {where}' if where else ''
    return (
        "SELECT coalesce(md5(string_agg(h, '' ORDER BY h)), md5('')) FROM ("  # nosec B608  table quoted, rest constant
        f'SELECT md5((to_jsonb(t){minus})::text) AS h FROM {quote_ident(table)} t{clause}) s'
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
    """The exact row count of every table of the live database."""
    tables = [row[0] for row in stack.psql(TABLES_SQL)]
    return {t: int(n) for t, n in stack.psql(count_sql(tables))}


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
    return Record(counts, hashes, parse_sha256sum(out.stdout))


def differences(
    want: Mapping[str, Any], got: Mapping[str, Any], ignore: Iterable[str] = ()
) -> list[str]:
    """The keys (outside ``ignore``) where ``want`` and ``got`` differ, including a key only one side holds."""
    skip = set(ignore)
    return sorted(k for k in (set(want) | set(got)) - skip if want.get(k) != got.get(k))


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
