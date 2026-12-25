"""Repair classes renamed before former names were recorded, then refold their projects
(``docs/design/class_rename_resolution_plan.md``, section 5).

No event records a class edit, so the proof of an old name is a stored pair of name and class id
whose class holds another name now: every counted writer took both from one registry entry. A pair
a merge explains is not a rename. ``db-migrate`` runs :func:`repair_renamed_classes` after the
schema is at head: it never fails an upgrade, stops after :data:`BUDGET_S` and resumes at its mark,
reads the rows once (a later rename records its own names), and sends nothing (the queued rebuilds are dispatched by the reaper once the workers run).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.config.database import DatabaseSettings
from src.core.logging import get_logger
from src.db.engine import run_with_engine
from src.db.repos import class_rename_repair as repo, config as config_repo
from src.db.repos.class_rename_repair import KEY
from src.db.repos.config_base import actor_label
from src.db.schema_upgrade import owner_connection
from src.db.session import async_session_factory, project_tx
from src.domain.results import RegistryClass, RegistrySnapshot
from src.services.curation.vlm_rows import COMBINED_VIA
from src.services.jobs.service import Outbox, start_job
from src.services.rejections import RequestRejectedError
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from sqlalchemy import Connection


logger = get_logger(__name__)

BATCH: Final = 50_000
"""Claim ids, or item keys, read in one transaction."""
BUDGET_S: Final = 30 * 60.0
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


def _record(
    conn: Connection, pairs: Sequence[repo.NamedPair], mark: dict[str, Any], report: ScanReport
) -> None:
    """Record what one range proves and, in the same transaction, the mark that passes it."""
    if pairs:
        projects = sorted({p.project_id for p in pairs})
        found = proven_names(pairs, repo.classes_of(conn, projects), report)
        report.recorded.update(repo.record_former_names(conn, found))
    repo.write_mark(conn, mark, by=actor_label())
    report.batches += 1


def scan(
    conn: Connection,
    *,
    batch: int = BATCH,
    budget_s: float = BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[ScanReport, bool]:
    """Read the claims, then the opinions, above the mark, one transaction per range:
    ``(report, whether both are read to their end)``. Nothing is read once both were."""
    report = ScanReport()
    deadline = clock() + budget_s
    with conn.begin():
        mark = repo.read_mark(conn) or {
            'claims_after': 0,
            'opinions_after': 0,
            'scan_done': False,
            'refolds_queued': [],
        }
        if mark['scan_done']:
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
            with conn.begin():
                pairs = (
                    repo.claim_pairs(conn, after, through)
                    if cursor == 'claims_after'
                    else repo.opinion_pairs(conn, after, through, refused_via=COMBINED_VIA)
                )
                mark[cursor] = through
                _record(conn, pairs, mark, report)
    mark['scan_done'] = True
    with conn.begin():
        repo.write_mark(conn, mark, by=actor_label())
    return report, True


async def _queue_refold(project: uuid.UUID) -> None:
    """Queue the project's ``fold_rebuild`` and mark it, in one transaction; nothing is sent."""
    async with async_session_factory()() as session, project_tx(session, project):
        await start_job(session, 'fold_rebuild', project, outbox=Outbox())
        held = await config_repo.get_deployment_setting(session, KEY)
        assert held is not None
        await config_repo.put_deployment_setting(
            session,
            key=KEY,
            value={**held.value, 'refolds_queued': [*held.value['refolds_queued'], str(project)]},
            expected_revision=held.revision,
        )


async def queue_refolds(projects: Sequence[uuid.UUID]) -> None:
    """A rebuild for each project. One that cannot be queued now is logged and left unmarked, so
    the next run tries it again."""
    for project in projects:
        try:
            await _queue_refold(project)
        except RequestRejectedError as exc:  # a rebuild of the project is already active
            logger.warning(
                'class_rename_refold_not_queued', project=str(project), error=str(exc.detail)
            )
        except Exception:
            logger.exception('class_rename_refold_failed', project=str(project))


def repair_renamed_classes() -> None:
    """The repair step of ``db-migrate``. Any error is logged and the upgrade goes on; the next
    run continues from the mark."""
    try:
        with owner_connection(DatabaseSettings.from_env()) as conn:
            report, done = scan(conn)
            with conn.begin():
                mark = repo.read_mark(conn) or {}
                queued = set(mark.get('refolds_queued', ()))
                due = (
                    [p for p in repo.repaired_projects(conn) if str(p) not in queued]
                    if done
                    else []
                )
        logger.info(
            'class_rename_repair',
            batches=report.batches,
            scan_done=done,
            recorded={str(p): n for p, n in report.recorded.items()},
            merged=report.merged,
            refused=report.refused,
        )
        if due:
            asyncio.run(run_with_engine(queue_refolds(due), 'op-migrate-rename', one_shot=True))
    except Exception:
        logger.exception('class_rename_repair_failed')


__all__ = [
    'BATCH',
    'BUDGET_S',
    'ScanReport',
    'proven_names',
    'queue_refolds',
    'repair_renamed_classes',
    'scan',
]
