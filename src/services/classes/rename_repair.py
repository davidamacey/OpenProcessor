"""Repair classes renamed before former names were recorded
(``docs/design/class_rename_resolution_plan.md``, section 5).

No event records a class edit, so the proof of an old name is a stored pair of name and class id
whose class holds another name now: every counted writer took both from one registry entry. A pair
a merge explains is not a rename. ``db-migrate`` runs :func:`repair_renamed_classes` after the
schema is at head. An error is logged and the upgrade goes on; a run stops after :data:`BUDGET_S`
and leaves its mark. The beat tick (:mod:`src.services.periodic.class_rename_repair`) continues
from the mark and queues the rebuild of each repaired project. The rows are read twice
(:data:`PASSES`), the second time :data:`READ_AGAIN_AFTER_S` after the first ended, whichever of the
two begins it: an old process still serving during the upgrade may rename a class after the first
reading passed it.
"""

from __future__ import annotations

import contextlib
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.config.database import DatabaseSettings
from src.core.logging import get_logger
from src.db.repos import class_rename_repair as repo
from src.db.repos.config_base import actor_label
from src.db.schema_upgrade import owner_connection
from src.domain.results import RegistryClass, RegistrySnapshot
from src.services.curation.vlm_rows import COMBINED_VIA
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from sqlalchemy import Connection

type Transaction = Callable[[], contextlib.AbstractContextManager[Connection]]
"""Each call is one short transaction over every project's rows."""


logger = get_logger(__name__)

BATCH: Final = 50_000
"""Claim ids, or item keys, read in one transaction."""
BUDGET_S: Final = 120.0
"""One run's reading time, checked between ranges. With a last statement at its limit a run stays
inside every deadline that starts ``db-migrate``: ``helm upgrade``'s default ``--timeout`` of 5
minutes (the chart's job allows 1800 s); compose sets none."""
PASSES: Final = 2
READ_AGAIN_AFTER_S: Final = 3600.0
_NAME_LIMIT: Final = 200


@dataclass
class ScanReport:
    batches: int = 0
    recorded: Counter[uuid.UUID] = field(default_factory=Counter)
    """Former names recorded, per project."""
    merged: int = 0
    """Pairs a merge explains."""
    refused: int = 0
    """Pairs that prove nothing: no such class, or no usable name."""
    passes_done: int = 0


def proven_names(
    pairs: Iterable[repo.NamedPair], classes: Iterable[repo.StoredClass], report: ScanReport
) -> list[repo.FormerNameRow]:
    """The former names ``pairs`` prove against ``classes``, spelled as the newest pair has them."""
    by_project: dict[uuid.UUID, dict[int, repo.StoredClass]] = {}
    for c in classes:
        by_project.setdefault(c.project_id, {})[c.class_id] = c
    registries = {
        project: RegistrySnapshot(
            tuple(
                RegistryClass(c.class_id, c.name, not c.deprecated, c.merged_into)
                for c in found.values()
            )
        )
        for project, found in by_project.items()
    }
    newest: dict[tuple[uuid.UUID, int, str], tuple[Any, str]] = {}
    for pair in pairs:
        key, spelled = normalize_class_name(pair.name), pair.name.strip()
        held = by_project.get(pair.project_id, {}).get(pair.class_id)
        if held is None or not key or len(spelled) > _NAME_LIMIT:
            report.refused += 1
            continue
        if held.name_key == key:
            continue
        registry = registries[pair.project_id]
        if any(
            normalize_class_name(c.name) == key and registry.reaches(c, pair.class_id)
            for c in registry.classes
        ):
            report.merged += 1
            continue
        at = (pair.project_id, pair.class_id, key)
        if at not in newest or pair.newest > newest[at][0]:
            newest[at] = (pair.newest, spelled)
    return [repo.FormerNameRow(*at, spelled) for at, (_, spelled) in newest.items()]


def _record(conn: Connection, pairs: Sequence[repo.NamedPair], report: ScanReport) -> None:
    """Record what one range proves."""
    projects = sorted({p.project_id for p in pairs})
    found = proven_names(pairs, repo.classes_of(conn, projects), report)
    new = repo.record_former_names(conn, found)
    if new:
        report.recorded.update(new)
        repo.bump_registries(conn, sorted(set(new)))


def scan(
    transaction: Transaction,
    *,
    batch: int = BATCH,
    budget_s: float = BUDGET_S,
    settle_s: float = READ_AGAIN_AFTER_S,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[ScanReport, bool]:
    """One pass at most over the claims, then the opinions, above the mark, one transaction per
    range: ``(report, whether this run read all it had to)``. A pass after the first begins only
    ``settle_s`` after the one before it ended, and nothing is read after :data:`PASSES` passes."""
    report = ScanReport()
    deadline = clock() + budget_s
    with transaction() as conn:
        mark = repo.read_mark(conn) or {'claims_after': 0, 'opinions_after': 0, 'passes_done': 0}
        report.passes_done = mark['passes_done']
        if mark['passes_done'] >= PASSES:
            return report, True
        begins_again = mark['passes_done'] and not (mark['claims_after'] or mark['opinions_after'])
        if begins_again and repo.mark_age_s(conn) < settle_s:
            return report, True
        ends = {
            'claims_after': repo.last_claim_id(conn),
            'opinions_after': repo.last_opinion_item(conn),
        }
    for cursor, last in ends.items():
        while mark[cursor] < last:
            if clock() >= deadline:
                return report, False
            after = mark[cursor]
            through = min(after + batch, last)
            with transaction() as conn:
                repo.limit_waits(conn)
                pairs = (
                    repo.claim_pairs(conn, after, through)
                    if cursor == 'claims_after'
                    else repo.opinion_pairs(conn, after, through, refused_via=COMBINED_VIA)
                )
                mark[cursor] = through
                if pairs:
                    _record(conn, pairs, report)
                repo.write_mark(conn, mark, by=actor_label())
                report.batches += 1
    report.passes_done = mark['passes_done'] + 1
    mark.update(claims_after=0, opinions_after=0, passes_done=report.passes_done)
    with transaction() as conn:
        repo.write_mark(conn, mark, by=actor_label())
    return report, True


def log_report(report: ScanReport, done: bool) -> None:
    logger.info(
        'class_rename_repair',
        batches=report.batches,
        scan_done=done,
        passes_done=report.passes_done,
        recorded={str(p): n for p, n in report.recorded.items()},
        merged=report.merged,
        refused=report.refused,
    )


@contextlib.contextmanager
def _in_transaction(conn: Connection) -> Iterator[Connection]:
    with conn.begin():
        yield conn


def repair_renamed_classes() -> None:
    """The repair step of ``db-migrate``. Any error is logged and the upgrade goes on; the beat
    tick continues from the mark."""
    try:
        with owner_connection(DatabaseSettings.from_env()) as conn:
            log_report(*scan(lambda: _in_transaction(conn)))
    except Exception:
        logger.exception('class_rename_repair_failed')


__all__ = [
    'BATCH',
    'BUDGET_S',
    'PASSES',
    'READ_AGAIN_AFTER_S',
    'ScanReport',
    'Transaction',
    'log_report',
    'proven_names',
    'repair_renamed_classes',
    'scan',
]
