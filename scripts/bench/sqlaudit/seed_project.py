#!/usr/bin/env python3
"""Seed one vehicle-style bench project at a chosen size (plan 18, section 5.3, project side). Bench only.

The core rows (photos, items, detections, claims, capture) come from the helpers of
``scripts/validation/ch2_seed_rows.py`` (``seed_core``, ``seed_space``, ``seed_region_boxes``, ``plan_item``), which
this script imports and does not copy; it adds what the gate does not have: 1 to 6 items per photo (mean 2.5), 300
classes in power-law use, import-validated and region-edit claims, vectors that are real public embeddings
replicated with small noise (``real_vectors.py``), three cluster partitions per space, near-duplicate groups, the
holdout, label operations, jobs, events, imports, exports, training, bake-off and config documents. Every derived
table is filled by the product's writers (``rebuild_states``, ``rebuild_tallies``, the partition, near-duplicate and
holdout services); the base rows go in by ``COPY``. The shapes are in ``seed_plan.py`` (tested offline).

    seed_project.py --project bench-p1 --photos 1000000 --embeddings DIR --free-gb 500 --report OUT.json

It refuses a slug that does not start with ``bench-``, a slug that exists, a database that holds a project that is
neither ``bench-`` nor named by ``--keep`` (the restored source library), a pool of embeddings that is not real, and a
run whose disk estimate exceeds ``--free-gb`` (``size_check.py``). It takes no lock: run it under the host lock, in a
throwaway container of the ``api-py`` service with the checkout's ``scripts/`` mounted read-only. The first run goes at
2,000 photos before the real one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from scripts.bench.sqlaudit import seed_clusters, seed_plan as plan, seed_records, size_check
from scripts.bench.sqlaudit.real_vectors import RealVectorError, RealVectors, literals_for
from scripts.validation import ch2_seed_rows as ch2


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable, Sequence

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
TARGET_PREFIX: Final = 'bench-'
CREATOR: Final = 'sqlaudit-seed'
PARTITION_TARGETS: Final = (('item', 'item'), ('region_box', 'box'))
"""``(cluster partition target, embedding space target)``."""


class SeedError(RuntimeError):
    """The seed cannot run as asked; the message says what to change."""


# ---------------------------------------------------------------- the guards, no database


def check_slug(slug: str) -> str:
    """``slug`` when it starts with ``bench-`` (and has something after it)."""
    if not slug.startswith(TARGET_PREFIX) or len(slug) == len(TARGET_PREFIX):
        raise SeedError(f'project {slug!r} does not start with {TARGET_PREFIX!r}: refusing')
    return slug


def foreign_projects(slugs: Iterable[str], keep: Collection[str] = ()) -> list[str]:
    """The slugs in the database that a bench seed did not make and may not sit beside (neither ``bench-`` nor kept)."""
    return sorted(s for s in slugs if not s.startswith(TARGET_PREFIX) and s not in keep)


def check_database(conn: Any, slug: str, keep: Collection[str]) -> None:
    rows = [r[0] for r in conn.execute('SELECT slug FROM projects').fetchall()]
    if slug in rows:
        raise SeedError(f'project {slug!r} exists: delete it or pick another slug')
    other = foreign_projects(rows, keep)
    if other:
        raise SeedError(
            f'the database holds projects a bench seed did not make: {other}; name the restored '
            'source library with --keep or use a database of bench- projects'
        )


# ---------------------------------------------------------------- the rows beyond the core seed


def item_batches(total: int, size: int = ch2.BATCH) -> Iterable[range]:
    for start in range(0, total, size):
        yield range(start, min(start + size, total))


def seed_extra_items(ctx: ch2.SeedContext) -> int:
    """Add items so that photo ``p`` holds :func:`seed_plan.items_on_photo` of them (the core seed gave it fewer);
    detections, opinions and claims follow the same per-item plan as the core's. Returns the items added."""
    conn = ctx.conn
    analysers = ch2.core_analysers(conn)
    ordinal = len(ctx.item_keys)
    after = 0
    for batch in item_batches(ctx.rows):
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s AND photo_key > %s '
                'ORDER BY photo_key LIMIT %s',
                (ctx.project, after, len(batch)),
            ).fetchall()
        ]
        after = keys[-1]
        on_photo = [
            key for photo, key in zip(batch, keys, strict=True)
            for _ in range(plan.extra_items_on_photo(photo))
        ]  # fmt: skip
        if not on_photo:
            continue
        ch2.copy_rows(
            conn, 'items', ('project_id', 'photo_key', 'crop_id'),
            ((ctx.project, p, ch2.wire_id(ctx.slug, 'item', ordinal + n)) for n, p in enumerate(on_photo)),
        )  # fmt: skip
        last = ctx.item_keys[-1]
        items = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM items WHERE project_id = %s AND item_key > %s '
                'ORDER BY item_key LIMIT %s',
                (ctx.project, last, len(on_photo)),
            ).fetchall()
        ]
        if len(items) != len(on_photo):
            raise SeedError(f'wrote {len(on_photo)} items but read back {len(items)} keys')
        ch2.write_item_rows(conn, *ch2.item_rows(ctx, ordinal, on_photo, items, analysers))
        ctx.item_keys.extend(items)
        ordinal += len(items)
        conn.commit()
        sys.stderr.write(f'extra items: {ordinal}\n')
    return ordinal - ctx.rows


def seed_claim_extras(
    ctx: ch2.SeedContext, imports: Sequence[uuid.UUID], use: plan.ClassUse, names: Sequence[str]
) -> dict[str, int]:
    """Import-validated class claims (5 % of the items) and region box edits (2 %), written as claims and folded
    by ``rebuild_states`` later. The payloads are built by the product's payload models."""
    from src.domain.claim_payloads import BoxMoved, ClassSet

    conn = ctx.conn
    counts = {'import_claims': 0, 'box_edits': 0}
    after = 0
    ordinal = 0
    while True:
        rows = conn.execute(
            'SELECT item_key, photo_key FROM items WHERE project_id = %s AND item_key > %s '
            'ORDER BY item_key LIMIT %s',
            (ctx.project, after, ch2.BATCH),
        ).fetchall()
        if not rows:
            return counts
        claims: list[tuple[Any, ...]] = []
        for offset, (_, photo) in enumerate(rows):
            i = ordinal + offset
            crop = ch2.wire_id(ctx.slug, 'item', i)
            if plan.has_import_claim(i):
                class_id = use.pick(plan.unit(plan.S_HUMAN_CLASS, i, 1))
                payload = ClassSet(
                    class_name=names[class_id], class_id_hint=class_id, label_source='import', via='import',
                    labeler='import',
                ).model_dump_json()  # fmt: skip
                claims.append(
                    ('import', f'import:{imports[i % len(imports)]}', ch2.wire_id(ctx.slug, 'op-import', i),
                     'class_set', 'item', photo, crop, None, ch2.BOX, 1, payload)
                )  # fmt: skip
                counts['import_claims'] += 1
            if plan.has_box_edit(i):
                payload = BoxMoved(
                    item_bbox=(0.1, 0.1, 0.5, 0.5), bbox=(0.12, 0.1, 0.52, 0.5), region_seq=1
                ).model_dump_json()
                claims.append(
                    ('human', CREATOR, ch2.wire_id(ctx.slug, 'op-box', i), 'box_moved', 'box', photo, crop,
                     'b0', ch2.BOX, 1, payload)
                )  # fmt: skip
                counts['box_edits'] += 1
        ch2.copy_rows(
            conn, 'claims',
            ('actor_kind', 'actor', 'op_id', 'kind', 'subject_kind', 'photo_key', 'subject_crop_id',
             'subject_box_id', 'subject_bbox', 'subject_frame', 'payload', 'project_id'),
            ((*c, ctx.project) for c in claims),
        )  # fmt: skip
        conn.commit()
        after = rows[-1][0]
        ordinal += len(rows)


def seed_real_vectors(ctx: ch2.SeedContext, vectors: RealVectors) -> dict[str, str]:
    """The item space (one vector per item) and the box space (one per region box), real embeddings with noise."""
    conn = ctx.conn
    items = list(range(len(ctx.item_keys)))
    tables = {
        'item': ch2.seed_space(
            ctx, target='item', subject_keys=ctx.item_keys, vectors=literals_for(vectors, items)
        )
    }
    boxes = conn.execute(
        'SELECT box_key, item_key FROM region_boxes WHERE project_id = %s ORDER BY box_key',
        (ctx.project,),
    ).fetchall()
    ordinals = np.searchsorted(np.asarray(ctx.item_keys), np.asarray([b[1] for b in boxes]))
    tables['box'] = ch2.seed_space(
        ctx,
        target='box',
        subject_keys=[b[0] for b in boxes],
        vectors=literals_for(vectors, ordinals.tolist(), salt=1),
    )
    return tables


def class_scheme(count: int) -> ch2.ClassScheme:
    use = plan.ClassUse.of(plan.active_classes(count))
    return ch2.ClassScheme(
        names=[plan.class_name(i) for i in range(count)],
        detector_class=lambda i: plan.detector_class(use, i),
        human_class=lambda i: plan.human_class(use, i),
    )


# ---------------------------------------------------------------- the run


def seed_base(
    conn: Any, slug: str, photos: int, vectors: RealVectors, dim: int
) -> tuple[ch2.SeedContext, dict[str, Any]]:
    """Everything written by ``COPY``: the project, its classes, photos, items, claims, region boxes, imports, jobs,
    events, records and the two vector spaces. Nothing derived yet."""
    project_plan = plan.plan_for_photos(photos)
    rows = plan.class_rows(project_plan.classes)
    project = ch2.make_project(
        conn,
        slug,
        classes=[(r.class_id, r.name, r.deprecated, r.merged_into, r.hotkey) for r in rows],
        created_by=CREATOR,
    )
    conn.commit()
    ctx = ch2.SeedContext(
        conn, project, slug, photos, dim, [], classes=class_scheme(project_plan.classes)
    )
    ch2.seed_core(ctx)
    added = seed_extra_items(ctx)
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (project, project_plan.import_entries),
        ).fetchall()
    ]
    imports = seed_records.seed_imports(conn, project, slug, project_plan.import_entries, keys)
    use = plan.ClassUse.of(plan.active_classes(project_plan.classes))
    claims = seed_claim_extras(ctx, imports, use, [r.name for r in rows])
    ch2.seed_region_boxes(ctx)
    written = {
        'extra_items': added,
        **claims,
        'jobs': seed_records.seed_jobs(conn, project, slug, project_plan.jobs),
        'events': seed_records.seed_events(
            conn, project, slug, project_plan.events, project_plan.jobs + plan.OPEN_JOBS
        ),
        **seed_records.seed_training_records(
            conn,
            project,
            slug,
            [r.name for r in rows if not r.deprecated],
            project_plan.exports,
            project_plan.training_runs,
            project_plan.bakeoff_runs,
        ),
    }
    seed_real_vectors(ctx, vectors)
    return ctx, written


def space_rows(conn: Any, project: uuid.UUID) -> dict[str, tuple[uuid.UUID, str, str]]:
    """``{embedding target: (space id, qualified vector table, model key)}`` of the project's two spaces."""
    rows = conn.execute(
        'SELECT s.target, s.id, s.vector_table, m.model_key FROM embedding_spaces s '
        'JOIN embedding_model_versions m ON m.id = s.model_version_id WHERE s.project_id = %s',
        (project,),
    ).fetchall()
    return {r[0]: (r[1], r[2], r[3]) for r in rows}


async def build_indexes(
    project: uuid.UUID, spaces: dict[str, tuple[Any, str, str]], rows: dict[str, int], dim: int
) -> None:
    """The product's index build for each space (``vector_index.build.build_index``), then its recorded spec."""
    from src.db.repos.embedding_spaces import set_vector_index
    from src.db.session import async_session_factory, project_tx
    from src.domain.embedding_spaces import VectorIndexSpec
    from src.services.vector_index.build import build_index

    for target, (space_id, table, _) in spaces.items():
        spec = VectorIndexSpec().sized(rows=rows[target], dim=dim)
        await build_index(table, spec)
        async with async_session_factory()() as session, project_tx(session, project):
            await set_vector_index(session, project, space_id, spec)


async def derive(
    ctx: ch2.SeedContext, spaces: dict[str, tuple[Any, str, str]], vectors: RealVectors, photos: int
) -> dict[str, Any]:
    """Everything the product's writers derive, in dependency order, then the final summaries."""
    from scripts.validation.ch2_fold_ranges import refold
    from src.db.session import async_session_factory
    from src.services.clustering.partitions import PartitionSpace

    project = ctx.project
    project_plan = plan.plan_for_photos(photos)
    report: dict[str, Any] = {}
    await ch2.activate_region_profile(project)
    report['rebuild_states'] = str(await refold(project))
    await build_indexes(
        project, spaces, {'item': len(ctx.item_keys), 'box': _box_count(ctx)}, ctx.vector_dim
    )
    item_space = spaces['item']
    report['near_dups'] = await seed_clusters.seed_near_dups(
        project, space_key=ch2.SPACE_KEY, item_keys=ctx.item_keys, frame_model_key=item_space[2]
    )
    boxes = ctx.conn.execute(
        'SELECT box_key, item_key FROM region_boxes WHERE project_id = %s ORDER BY box_key',
        (project,),
    ).fetchall()
    ordinals = np.searchsorted(
        np.asarray(ctx.item_keys), np.asarray([b[1] for b in boxes])
    ).tolist()
    subjects = {
        'item': [(k, i, plan.base_vector(i, vectors.size)) for i, k in enumerate(ctx.item_keys)],
        'region_box': [(b[0], o, plan.base_vector(o, vectors.size)) for b, o in zip(boxes, ordinals, strict=True)],
    }  # fmt: skip
    report['partitions'] = {}
    for target, space_target in PARTITION_TARGETS:
        _, table, model_key = spaces[space_target]
        space = PartitionSpace(table, f'{model_key}@v1', ch2.SPACE_KEY)
        clusters = plan.clusters_for(len(subjects[target]))
        report['partitions'][target] = await seed_clusters.seed_partitions(
            project, target=target, space=space, subjects=subjects[target], clusters=clusters
        )
    report['holdout'] = await seed_clusters.seed_holdout(ctx.slug)
    report['config_documents'] = await seed_records.seed_config_documents(project)
    crops = [str(ch2.wire_id(ctx.slug, 'item', i)) for i in range(min(len(ctx.item_keys), 5_000))]
    report['label_operations'] = await seed_records.seed_label_operations(
        project, ctx.slug, project_plan.label_ops, project_plan.label_ops_undone, crops
    )
    report['rebuild_tallies'] = await ch2.settle(project)
    from src.db.repos import sum_compact

    await sum_compact.compact_all(async_session_factory(), project)
    return report


def _box_count(ctx: ch2.SeedContext) -> int:
    return int(
        ctx.conn.execute(
            'SELECT count(*) FROM region_boxes WHERE project_id = %s', (ctx.project,)
        ).fetchone()[0]
    )


def vacuum_analyze(conn: Any) -> None:
    """``VACUUM (ANALYZE)`` of the database (https://www.postgresql.org/docs/18/sql-vacuum.html): statistics for the
    planner and a visibility map for index-only scans, as the measured plans need."""
    conn.autocommit = True
    conn.execute('VACUUM (ANALYZE)')


def seed(
    slug: str, photos: int, embeddings: Path, dim: int, keep: Collection[str], free_bytes: int
) -> dict[str, Any]:
    from src.db.engine import run_with_engine

    check_slug(slug)
    project_plan = plan.plan_for_photos(photos)
    need = size_check.estimate_for(project_plan)
    size_check.check_free(need, free_bytes, f'seeding {slug}')
    if photos >= plan.P2_PHOTOS and not size_check.p2_allowed(free_bytes, need):
        raise size_check.StopRuleError(
            f'P2 needs twice its estimate free after P1 ({2 * need / 1e9:.1f} GB): stopping before it starts'
        )
    vectors = RealVectors(embeddings, dim)
    with ch2.connect_super() as sa:
        conn = ch2.raw_of(sa)
        check_database(conn, slug, keep)
        ctx, report = seed_base(conn, slug, photos, vectors, dim)
        spaces = space_rows(conn, ctx.project)
        derived = asyncio.run(
            run_with_engine(derive(ctx, spaces, vectors, photos), 'op-sqlaudit-seed')
        )
        report |= derived
        report['row_counts'] = ch2.row_counts(conn, ctx.project)
        report['plan'] = project_plan.__dict__
        vacuum_analyze(conn)
    return report


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--project', required=True, help=f'slug of the project to create ({TARGET_PREFIX}...)'
    )
    parser.add_argument(
        '--photos', type=int, required=True, help='photos (1000000 is P1; items are 2.5 per photo)'
    )
    parser.add_argument(
        '--embeddings',
        type=Path,
        required=True,
        help='directory of vectors.f32.npy (export_embeddings.py)',
    )
    parser.add_argument('--vector-dim', type=int, default=1024)
    parser.add_argument(
        '--keep',
        action='append',
        default=[],
        help='slug of a non-bench project that may stay (the source library)',
    )
    parser.add_argument(
        '--free-gb',
        type=float,
        required=True,
        help='free disk of the database host, GB (the stop rule)',
    )
    parser.add_argument('--report', type=Path, help='write the JSON report here')
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from src.services.projects.script_binding import bind_script_actor

    a = parse(argv)
    bind_script_actor('sqlaudit project seed')
    try:
        report = seed(a.project, a.photos, a.embeddings, a.vector_dim, a.keep, int(a.free_gb * 1e9))
    except (SeedError, RealVectorError, size_check.StopRuleError, ch2.GateScriptError) as exc:
        sys.stderr.write(f'error: {exc}\n')
        return 2
    text = json.dumps(report, indent=2, default=str)
    if a.report:
        a.report.write_text(text + '\n', encoding='utf-8')
    sys.stderr.write(text + '\n')
    sys.stdout.write(a.project + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
