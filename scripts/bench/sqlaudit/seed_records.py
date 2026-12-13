"""The record rows of a seeded project that no item owns: jobs, events, imports, exports, training, bake-off,
label operations and config documents (plan 18, section 5.3, the bottom half of the table).

Bulk rows go in by ``COPY`` (https://www.postgresql.org/docs/18/sql-copy.html) as the superuser through the
``ch2_seed_rows.copy_rows`` helper; the rows a product service writes (label operations, config documents)
go through that service. Every row is a function of its number and :data:`seed_plan.SEED`.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final

from scripts.bench.sqlaudit import seed_plan as plan
from scripts.validation.ch2_seed_rows import copy_rows, wire_id


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

ANCHOR: Final = datetime(2026, 12, 1, tzinfo=UTC)
"""The newest moment of the seeded history; every row is older."""
ACTOR: Final = 'sqlaudit-seed'
FINISHED_MIX: Final = (
    ('completed', 0.80),
    ('failed', 0.12),
    ('cancelled', 0.05),
    ('completed_with_errors', 0.03),
)
OPEN_STATUSES: Final = ('queued', 'paused', 'interrupted')
EVENT_TYPES: Final = (
    'job.progress', 'job.finished', 'job.failed', 'job.cancelled', 'near_dup.run', 'cluster.activation',
)  # fmt: skip
IMPORT_IMAGE_MIX: Final = (('written', 0.90), ('skipped', 0.05), ('failed', 0.03), ('undone', 0.02))
CONFIG_KIND_COUNTS: Final = (
    ('prompt_pack', 10), ('region_profile', 10), ('open_vocab_set', 5), ('cluster_profile', 10),
    ('assist_loop_preset', 5), ('ingest_profile', 5), ('near_dup_profile', 5),
)  # fmt: skip
"""Fifty documents by kind; each has one to four revisions. Only the region and near-duplicate profiles are
activated (their bodies are the product's own); the others are rows of the right size and shape."""
RECORD_JOB_KINDS: Final = {'import': 'dataset_import', 'train': 'train', 'bakeoff': 'bakeoff'}


def pick(mix: Sequence[tuple[str, float]], u: float) -> str:
    """The name of the entry of ``mix`` (shares summing to 1) that ``u`` of ``[0, 1)`` falls in."""
    total = 0.0
    for name, share in mix:
        total += share
        if u < total:
            return name
    return mix[-1][0]


def job_id(slug: str, n: int) -> uuid.UUID:
    return wire_id(slug, 'job', n)


def _kinds() -> list[Any]:
    from src.config.job_kinds import KINDS

    return sorted(
        (k for k in KINDS.values() if k.project_scope in ('project', 'either')),
        key=lambda k: k.name,
    )


def job_rows(
    project: uuid.UUID, slug: str, count: int, open_jobs: int
) -> Iterator[tuple[Any, ...]]:
    """``count`` finished jobs (completed, failed, cancelled, with errors) and ``open_jobs`` open ones."""
    kinds = _kinds()
    for n in range(count + open_jobs):
        kind = kinds[plan.mix(plan.S_JOB, n) % len(kinds)]
        created = ANCHOR - timedelta(seconds=(count + open_jobs - n) * 9)
        is_open = n >= count
        status = (
            OPEN_STATUSES[n % len(OPEN_STATUSES)]
            if is_open
            else pick(FINISHED_MIX, plan.unit(plan.S_JOB, n, 1))
        )
        started = None if is_open and status == 'queued' else created + timedelta(seconds=2)
        finished = (
            None if is_open else created + timedelta(seconds=2 + plan.mix(plan.S_JOB, n, 2) % 600)
        )
        failed = status == 'failed'
        yield (
            job_id(slug, n), project, kind.name, '', kind.queue, status, '{}', '{}',
            None if is_open else json.dumps({'bench': True}),
            'bench_failure' if failed else None, 'seeded failure' if failed else None,
            0 if is_open and status == 'queued' else 1, kind.max_attempts,
            timedelta(seconds=kind.max_queue_wait_s), ACTOR,
            f'bench-{n:09d}', created, created, started, finished, finished or created,
            'user' if status == 'paused' else None,
        )  # fmt: skip


JOB_COLUMNS: Final = (
    'id', 'project_id', 'kind', 'scope', 'queue', 'status', 'params', 'progress', 'result', 'error_code',
    'error_message', 'attempt', 'max_attempts', 'max_queue_wait', 'requested_by', 'idempotency_key',
    'created_at', 'queued_at', 'started_at', 'finished_at', 'updated_at', 'pause_reason',
)  # fmt: skip


def seed_jobs(conn: Any, project: uuid.UUID, slug: str, count: int) -> int:
    """Finished and failed and cancelled jobs, and the open ones; the number of rows."""
    copy_rows(conn, 'jobs', JOB_COLUMNS, job_rows(project, slug, count, plan.OPEN_JOBS))
    conn.commit()
    return count + plan.OPEN_JOBS


def event_rows(project: uuid.UUID, slug: str, count: int, jobs: int) -> Iterator[tuple[Any, ...]]:
    for n in range(count):
        kind = plan.mix(plan.S_EVENT, n) % len(EVENT_TYPES)
        owner = job_id(slug, plan.mix(plan.S_EVENT, n, 1) % jobs) if kind < 4 else None
        yield (
            project, owner, EVENT_TYPES[kind], json.dumps({'bench': n % 1000}),
            ANCHOR - timedelta(seconds=(count - n) // 2),
        )  # fmt: skip


def seed_events(conn: Any, project: uuid.UUID, slug: str, count: int, jobs: int) -> int:
    copy_rows(
        conn, 'events', ('project_id', 'job_id', 'type', 'payload', 'created_at'),
        event_rows(project, slug, count, jobs),
    )  # fmt: skip
    conn.commit()
    return count


def _record_job(
    conn: Any, project: uuid.UUID, slug: str, label: str, n: int, kind: str
) -> uuid.UUID:
    from src.config.job_kinds import KINDS

    owner = wire_id(slug, f'{label}-job', n)
    conn.execute(
        'INSERT INTO jobs (id, project_id, kind, scope, queue, status, params, progress, result, attempt, '
        'max_attempts, max_queue_wait, requested_by, created_at, queued_at, started_at, finished_at) '
        "SELECT %s, %s, %s, '', %s, 'completed', '{}', '{}', '{}', 1, 3, interval '1 day', %s, %s, %s, %s, %s",
        (owner, project, kind, KINDS[kind].queue, ACTOR, ANCHOR, ANCHOR, ANCHOR, ANCHOR),
    )
    return owner


def import_id(slug: str, n: int) -> uuid.UUID:
    return wire_id(slug, 'import', n)


def seed_imports(
    conn: Any, project: uuid.UUID, slug: str, entries: int, photos: Sequence[int]
) -> list[uuid.UUID]:
    """Three dataset imports; the first holds ``entries`` images, the others a tenth and a hundredth."""
    ids = []
    for n, share in enumerate(plan.IMPORT_SHARES):
        owner = _record_job(conn, project, slug, 'import', n, RECORD_JOB_KINDS['import'])
        conn.execute(
            'INSERT INTO dataset_imports (id, project_id, job_id, source_key, dataset_name, format, mapping, '
            "options, report, created_at) VALUES (%s, %s, %s, %s, %s, 'yolo', '{}', '{}', '{}', %s)",
            (import_id(slug, n), project, owner, f'bench-source-{n}', f'bench-import-{n}', ANCHOR),
        )
        count = max(1, round(entries * share))
        copy_rows(
            conn, 'dataset_import_images', ('import_id', 'image_key', 'photo_key', 'status', 'error', 'detail'),
            (
                (import_id(slug, n), f'img_{i:07d}.jpg', photos[i % len(photos)],
                 (status := pick(IMPORT_IMAGE_MIX, plan.unit(plan.S_JOB, n, i))),
                 'unreadable' if status == 'failed' else None, '{}')
                for i in range(count)
            ),
        )  # fmt: skip
        ids.append(import_id(slug, n))
    conn.commit()
    return ids


def seed_training_records(
    conn: Any,
    project: uuid.UUID,
    slug: str,
    classes: Sequence[str],
    exports: int,
    runs: int,
    bakeoffs: int,
) -> dict[str, int]:
    """Dataset exports (with the photos they hold), training runs over them and bake-off runs."""
    export_ids = []
    for n in range(exports):
        export = wire_id(slug, 'export', n)
        export_ids.append(export)
        conn.execute(
            'INSERT INTO dataset_exports (id, project_id, kind, class_names, manifest_sha256, artifact_prefix, '
            'split_seed, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)',
            (export, project, 'yolo' if n % 2 == 0 else 'single_class', list(classes), f'{n:064x}',
             f'exports/{slug}/{n}', n, ANCHOR),
        )  # fmt: skip
    for n in range(runs):
        owner = _record_job(conn, project, slug, 'train', n, RECORD_JOB_KINDS['train'])
        conn.execute(
            'INSERT INTO training_runs (id, project_id, job_id, dataset_export_id, spec, class_names, family, '
            'base_model, artifact_prefix, created_at, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)',
            (wire_id(slug, 'train', n), project, owner, export_ids[n % len(export_ids)] if export_ids else None,
             '{}', list(classes), 'yolo', 'yolo11n', f'training/{slug}/{n}', ANCHOR, ANCHOR),
        )  # fmt: skip
    for n in range(bakeoffs):
        owner = _record_job(conn, project, slug, 'bakeoff', n, RECORD_JOB_KINDS['bakeoff'])
        conn.execute(
            'INSERT INTO bakeoff_runs (job_id, project_id, eval_dataset_key, models, created_at) '
            "VALUES (%s, %s, %s, '[]', %s)",
            (owner, project, f'bench-eval-{n}', ANCHOR),
        )
    conn.commit()
    return {'dataset_exports': exports, 'training_runs': runs, 'bakeoff_runs': bakeoffs}


def label_op_counts(requested: int, bulk_keep: int, single_keep: int) -> tuple[int, int]:
    """``(bulk, single)`` label operations to write for ``requested``: the product prunes the oldest beyond
    ``bulk_keep`` bulk and ``single_keep`` single operations when it opens one (``human.open_operation``), so a
    project cannot hold more; the share of the plan's 20,000 that fits is written, a fifth of it bulk."""
    wanted_bulk = max(1, requested // 5)
    return min(wanted_bulk, bulk_keep), min(requested - wanted_bulk, single_keep)


def op_is_undone(n: int, count: int, undone: int) -> bool:
    """Operation ``n`` of ``count`` is one of the ``undone`` that were undone (spread evenly)."""
    return undone > 0 and n % max(1, count // undone) == 0 and n // max(1, count // undone) < undone


async def seed_label_operations(
    project: uuid.UUID, slug: str, requested: int, undone: int, crop_ids: Sequence[str]
) -> dict[str, int]:
    """Label operations through the product's own writer (``record.human.open_operation``), then marked
    written or undone (``records.save_label_operation``; the share of the plan's undone ones). A bulk operation names a finished job that
    holds its items (``job_items``). Returns the counts written."""
    from sqlalchemy import text

    from src.db.repos.records import save_label_operation
    from src.db.session import async_session_factory, project_tx
    from src.services.record import human

    bulk, single = label_op_counts(requested, human.LABEL_OPS_KEEP, human.SINGLE_LABEL_OPS_KEEP)
    total = bulk + single
    undone = max(1, round(total * undone / requested))
    for n in range(total):
        is_bulk = n < bulk
        owner = job_id(slug, n) if is_bulk else None
        async with async_session_factory()() as session, project_tx(session, project):
            op = await human.open_operation(
                session, project, kind='batch_label' if is_bulk else 'label', created_by=ACTOR,
                params={'bench': n}, job_id=owner,
            )  # fmt: skip
            if is_bulk:
                members = [
                    crop_ids[(n * 7 + k) % len(crop_ids)] for k in range(min(50, len(crop_ids)))
                ]
                await session.execute(
                    text(
                        'INSERT INTO job_items (job_id, position, item_id) '
                        'SELECT :job, t.p, t.i FROM unnest(CAST(:ids AS text[])) WITH ORDINALITY AS t(i, p)'
                    ),
                    {'job': owner, 'ids': members},
                )
            undone_now = op_is_undone(n, total, undone)
            await save_label_operation(
                session, project, op, status='undone' if undone_now else 'written',
                params={'bench': n}, undone_at=ANCHOR if undone_now else None,
            )  # fmt: skip
    return {'label_operations': total, 'label_operations_undone': undone}


def document_counts() -> list[tuple[str, int, int]]:
    """``(kind, index, revisions)`` of each of the :data:`plan.CONFIG_DOCS` documents."""
    out: list[tuple[str, int, int]] = []
    for kind, count in CONFIG_KIND_COUNTS:
        out.extend((kind, i, 1 + plan.mix(plan.S_OP, len(out)) % 4) for i in range(count))
    return out


async def seed_config_documents(project: uuid.UUID) -> int:
    """The fifty documents of :data:`CONFIG_KIND_COUNTS` with their revisions, through the config repository."""
    from scripts.validation.ch2_seed_rows import REGION_PROFILE_BODY
    from src.db.repos import config as config_repo
    from src.db.session import async_session_factory, project_tx

    written = 0
    if len(document_counts()) != plan.CONFIG_DOCS:
        msg = f'the document plan holds {len(document_counts())} documents, not {plan.CONFIG_DOCS}'
        raise RuntimeError(msg)
    for kind, index, revisions in document_counts():
        body = (
            dict(REGION_PROFILE_BODY) if kind == 'region_profile' else {'bench': kind, 'n': index}
        )
        async with async_session_factory()() as session, project_tx(session, project):
            doc = await config_repo.save_config(
                session, project_id=project, kind=kind, name=f'bench_{kind}_{index:02d}', body=body,
                expected_revision=None, by=ACTOR,
            )  # fmt: skip
            for _ in range(revisions - 1):
                doc = await config_repo.save_config(
                    session, project_id=project, kind=kind, name=doc.name,
                    body={**body, 'revision': doc.revision + 1}, expected_revision=doc.revision, by=ACTOR,
                )  # fmt: skip
        written += 1
    return written
