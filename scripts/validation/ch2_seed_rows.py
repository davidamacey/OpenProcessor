#!/usr/bin/env python3
"""Fill a project with N synthetic photos for the chapter 2 gate (and hold the helpers its scripts share).

One item and one detection per photo, except that one item in ten sits on the photo of the item before it
(:data:`SHARED_EVERY`; its own photo holds none). Photos are stored in time order (:data:`PHOTO_SPACING`), as a
library's are. The rows go in by ``COPY`` (psycopg 3,
https://www.psycopg.org/psycopg3/docs/basic/copy.html) as the superuser, in batches; the derived tables
are then filled by the product's own code: ``rebuild_states`` (``src/services/record/rebuild.py``) for
``item_state`` and ``box_state``, ``rebuild_tallies`` (``src/db/repos/sum_compact.py``) for the summaries.

Per item ``i`` (see :func:`plan_item`): the detector is one of two analysers (half each); one item in a hundred is
a box a person drew (an ``item_drawn`` claim and no detection, so the detector's confidence and class name are
missing on it, as a project that runs a detector looks); one item in two has a
``vlm`` class opinion; one in ten a human ``class_set`` claim; one in a hundred a human ``excluded`` claim with
the reason ``left_out_of_training``; every photo has a capture row, a third of them with a position. The vector
table of one space holds a vector for every item (the pool of 4096 distinct vectors is reused: the gate's
plan tests look at plans and counts, not at nearest neighbours). :func:`seed_region_boxes` adds the region
stage's rows: one box per item and a second on one item in four (all four box states), an OCR reading on
one box in five, and an OCR line (with its word copy) on one item in three.

Usage:

    python scripts/validation/ch2_seed_rows.py 1000000 --project ch2-seed-1m [--vector-dim 1024]
    python scripts/validation/ch2_seed_rows.py --list-plan-tests      # the validated plan-test list

It prints the project slug as its last line. It takes no lock; run it under the host lock.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from psycopg import sql


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
    from contextlib import AbstractContextManager

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PLAN_TESTS_FILE: Final = Path(__file__).with_name('ch2_plan_tests.txt')
PLAN_TESTS_DIR: Final = 'tests/db/'
NS: Final = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
BATCH: Final = 50_000
CLASS_COUNT: Final = 20
PHOTO_SPACING: Final = timedelta(minutes=3)
"""Time between two photos: a library is written in time order, so ``created_at`` rises with the photo
(1,000,000 photos span about six years and the last fourteen days are a narrow range)."""
SHARED_EVERY: Final = 10
"""Item ``i`` with ``i % SHARED_EVERY == 1`` sits on the photo of item ``i - 1``: a photo holding two
objects, one of them a human-labelled one, as a multi-object library has (the photo that item's own
number would give holds no object)."""
VECTOR_POOL: Final = 4096
SPACE_KEY: Final = 'pe_core_v1'
EXCLUDE_REASON: Final = 'left_out_of_training'
BOX: Final = '{0.1,0.1,0.5,0.5}'
DRAWN_BOX: Final = [0.1, 0.1, 0.5, 0.5]
""":data:`BOX` as the ``item_drawn`` payload holds it."""
ANALYSER_DIGEST: Final = 'c' * 64
EPOCH: Final = datetime(2020, 1, 1, tzinfo=UTC).replace(
    tzinfo=None
)  # the capture columns are naive
COUNT_TABLES: Final = (
    'photos', 'items', 'detections', 'class_opinions', 'claims', 'photo_capture',
    'item_state', 'region_boxes', 'box_texts', 'box_state', 'text_lines', 'sum_items', 'sum_review',
    'photo_counts',
)  # fmt: skip


class GateScriptError(RuntimeError):
    """A gate script cannot run as asked; the message names what to fix."""


# ---------------------------------------------------------------- pure helpers


@dataclass(frozen=True)
class ItemPlan:
    detector: int
    """0 or 1: which of the two detector analysers made the detection."""
    class_id: int
    opinion: bool
    human_class: bool
    drawn: bool
    """A box a person drew and labelled (a subset of ``human_class``): no detection, an ``item_drawn`` claim."""
    excluded: bool
    located: bool


def plan_item(i: int) -> ItemPlan:
    """What the seed writes for item ``i`` (0-based); deterministic, so a re-seed gives equal rows."""
    return ItemPlan(
        detector=i % 2,
        class_id=i % CLASS_COUNT,
        opinion=i % 2 == 0,
        human_class=i % 10 == 0,
        drawn=i % 100 == 0,
        excluded=i % 100 == 99,
        located=i % 3 == 0,
    )


def wire_id(slug: str, kind: str, i: int) -> uuid.UUID:
    return uuid.uuid5(NS, f'{slug}:{kind}:{i}')


def class_name(class_id: int) -> str:
    return f'ch2_class_{class_id:02d}'


def read_plan_tests(path: Path = PLAN_TESTS_FILE) -> list[str]:
    """The files of ``ch2_plan_tests.txt``: one per line, each under ``tests/db/``, none twice.

    Raises:
        GateScriptError: a blank line, a duplicate or a path outside ``tests/db/``.
    """
    lines = path.read_text(encoding='utf-8').splitlines()
    seen: set[str] = set()
    for number, line in enumerate(lines, 1):
        name = line.strip()
        where = f'{path.name}:{number}'
        if not name:
            raise GateScriptError(f'{where}: blank line')
        if not name.startswith(PLAN_TESTS_DIR) or not name.endswith('.py') or '..' in name:
            raise GateScriptError(f'{where}: {name!r} is not a file under {PLAN_TESTS_DIR}')
        if name in seen:
            raise GateScriptError(f'{where}: {name!r} is listed twice')
        seen.add(name)
    return lines


SEED_MARKERS: Final = ('OP_CH2_SEED_PROJECT', 'seeded_project')
"""What a test file names when it reads the seeded project (directly, or through ``_item_read_support``)."""


def seed_readers(files: Sequence[str], root: Path = REPO_ROOT) -> list[str]:
    """The files of ``files`` that read the seeded project. The others build their own data at their own
    size, so running them in the gate repeats the wave sweep and proves nothing the sweep does not."""
    return [
        f for f in files if any(m in (root / f).read_text(encoding='utf-8') for m in SEED_MARKERS)
    ]


def require_project(value: str | None) -> str:
    """A project slug, or an error naming the missing argument (fail closed)."""
    if not value or not value.strip():
        raise GateScriptError('--project is required: the slug of the seeded project')
    return value.strip()


def project_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--project', required=True, help='slug of the seeded project')
    return parser


# ---------------------------------------------------------------- database access


def bind_gate_actor(reason: str) -> None:
    """Act as the system for this process, as every script entry point does (``bind_script_actor``): each
    scoped transaction binds its scope with an actor, and the database refuses a bind with none
    (``actor_not_set``). Every ``ch2_*`` script, and each child process it starts, calls it once in ``main``
    before its first transaction."""
    from src.services.projects.script_binding import bind_script_actor

    bind_script_actor(reason)


@dataclass(frozen=True)
class ClassScheme:
    """The project's classes when it has more than the gate's twenty: the name of each class id, the
    detector's class of item ``i`` and the class a person's ``class_set`` gives it."""

    names: Sequence[str]
    detector_class: Callable[[int], int]
    human_class: Callable[[int], int]


@dataclass
class SeedContext:
    conn: Any
    """A psycopg connection as the superuser (it bypasses row security; the seed is a bulk load)."""
    project: uuid.UUID
    slug: str
    rows: int
    vector_dim: int
    item_keys: list[int]
    """``item_keys[i]`` is the key of item ``i``."""
    newest: datetime = field(default_factory=lambda: datetime.now(UTC))
    """The ``created_at`` of the last photo."""
    classes: ClassScheme | None = None
    """``None``: the gate's twenty ``ch2_class_NN`` classes in the order of :func:`plan_item`."""


def connect_super() -> AbstractContextManager[Any]:
    """A context manager for the superuser connection in plain (non-async) code."""
    from src.db.engine import one_off_connection

    return one_off_connection('super', 'op-ch2-gate')


def raw_of(sa: Any) -> Any:
    return sa.connection.driver_connection


def project_id_of(conn: Any, slug: str) -> uuid.UUID:
    row = conn.execute('SELECT id FROM projects WHERE slug = %s', (slug,)).fetchone()
    if row is None:
        raise GateScriptError(f'no project {slug!r}: run the seed first')
    return uuid.UUID(str(row[0]))


def copy_rows(conn: Any, table: str, columns: Sequence[str], rows: Any) -> None:
    sql = f'COPY {table} ({", ".join(columns)}) FROM STDIN'  # nosec B608  fixed names of this file
    with conn.cursor() as cur, cur.copy(sql) as copy:
        for row in rows:
            copy.write_row(row)


def _keys_after(
    conn: Any, table: str, key: str, project: uuid.UUID, after: int, n: int
) -> list[int]:
    rows = conn.execute(
        f'SELECT {key} FROM {table} WHERE {key} > %s AND project_id = %s ORDER BY {key} LIMIT %s',  # nosec B608
        (after, project, n),
    ).fetchall()
    keys = [r[0] for r in rows]
    if len(keys) != n:
        raise GateScriptError(f'{table}: wrote {n} rows but read back {len(keys)} keys')
    return keys


def _analyser(conn: Any, name: str) -> int:
    conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('detector', %s, '1', %s) "
        'ON CONFLICT DO NOTHING',
        (name, ANALYSER_DIGEST),
    )
    analyser_id: int = conn.execute(
        "SELECT analyser_id FROM analysers WHERE kind = 'detector' AND name = %s AND version = '1' "
        'AND config_sha256 = %s',
        (name, ANALYSER_DIGEST),
    ).fetchone()[0]
    return analyser_id


ClassRowTuple = tuple[int, str, bool, int | None, str | None]
"""``(class id, name, deprecated, merged into, hotkey letter)``: a registry row of :func:`make_project`."""


def gate_classes() -> list[ClassRowTuple]:
    """The gate's twenty classes."""
    return [(i, class_name(i), False, None, None) for i in range(CLASS_COUNT)]


def make_project(
    conn: Any,
    slug: str,
    *,
    classes: Sequence[ClassRowTuple] | None = None,
    created_by: str = 'ch2-gate',
) -> uuid.UUID:
    """The project row, its class registry and its classes (merged ones after the class they merge into)."""
    rows = list(classes) if classes is not None else gate_classes()
    if conn.execute('SELECT 1 FROM project_slugs WHERE slug = %s', (slug,)).fetchone():
        raise GateScriptError(f'project {slug!r} exists: pick another slug or delete it first')
    project = uuid.uuid4()
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, %s)",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug, created_by),
    )
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, %s)',
        (project, len(rows)),
    )
    for class_id, name, deprecated, merged_into, hotkey in rows:
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key, deprecated, merged_into, '
            'hotkey_letter) VALUES (%s, %s, %s, %s, %s, %s, %s)',
            (project, class_id, name, name, deprecated, merged_into, hotkey),
        )
    return project


# ---------------------------------------------------------------- the core seed


def photo_created_at(newest: datetime, rows: int, i: int) -> datetime:
    """When photo ``i`` (0-based) of ``rows`` was stored: oldest first, :data:`PHOTO_SPACING` apart."""
    return newest - (rows - 1 - i) * PHOTO_SPACING


def item_photos(start: int, photos: list[int]) -> list[int]:
    """The photo of each item of a batch that starts at item ``start`` (a multiple of :data:`SHARED_EVERY`)
    and whose own photos are ``photos``: see :data:`SHARED_EVERY`."""
    return [
        photos[offset - 1] if (start + offset) % SHARED_EVERY == 1 else photo
        for offset, photo in enumerate(photos)
    ]


def _photo_rows(ctx: SeedContext, start: int, stop: int) -> Iterator[tuple[Any, ...]]:
    for i in range(start, stop):
        yield (
            ctx.project, wire_id(ctx.slug, 'photo', i), i.to_bytes(16, 'big'),
            f'ch2/{ctx.slug}/{i}.jpg', 10_000 + i % 5000, 640, 480, 1, 'gpu', 'ch2-seed',
            f'ch2-seed-{start}', photo_created_at(ctx.newest, ctx.rows, i),
        )  # fmt: skip


def item_rows(
    ctx: SeedContext,
    start: int,
    on_photo: Sequence[int],
    items: Sequence[int],
    analysers: tuple[int, int],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """The detections, class opinions and claims of the items ``start`` onward, item ``n`` on photo ``on_photo[n]``."""
    detections, opinions, claims = [], [], []
    scheme = ctx.classes
    for offset, (photo, item) in enumerate(zip(on_photo, items, strict=True)):
        i = start + offset
        plan = plan_item(i)
        class_id = plan.class_id if scheme is None else scheme.detector_class(i)
        name = class_name(class_id) if scheme is None else scheme.names[class_id]
        if not plan.drawn:
            detections.append(
                (ctx.project, photo, item, analysers[plan.detector], BOX, name, 0.9)
            )  # fmt: skip
        if plan.opinion:
            opinions.append(
                (item, ctx.project, 'vlm', analysers[0], name, class_id, 'matched', 0.8)
            )  # fmt: skip
        crop = wire_id(ctx.slug, 'item', i)
        if plan.drawn:
            # the drawing and its label are one operation, as POST /images/{image_id}/items writes them
            drawn = json.dumps({'bbox': DRAWN_BOX})
            claims.append(_claim(ctx, i, 'item_drawn', photo, crop, drawn, op='class_set'))
        if plan.human_class:
            human_id = (class_id + 1) % CLASS_COUNT if scheme is None else scheme.human_class(i)
            human_name = class_name(human_id) if scheme is None else scheme.names[human_id]
            payload = json.dumps(
                {
                    'class_name': human_name,
                    'class_id_hint': human_id,
                    'label_source': 'human', 'via': 'single', 'labeler': 'human',
                }
            )  # fmt: skip
            claims.append(_claim(ctx, i, 'class_set', photo, crop, payload))
        if plan.excluded:
            claims.append(
                _claim(ctx, i, 'excluded', photo, crop, json.dumps({'reason': EXCLUDE_REASON}))
            )
    return detections, opinions, claims


def capture_rows(
    ctx: SeedContext, start: int, own_photos: Sequence[int], analyser: int
) -> list[tuple[Any, ...]]:
    """The capture row of each own photo of a batch that starts at item ``start``."""
    rows = []
    for offset, own in enumerate(own_photos):
        i = start + offset
        located = plan_item(i).located
        taken = EPOCH + timedelta(minutes=i)
        rows.append(
            (own, ctx.project, analyser, taken, taken, 'ok', located,
             47.0 + (i % 1000) / 1000 if located else None, 8.0 + (i % 997) / 1000 if located else None)
        )  # fmt: skip
    return rows


def _claim(
    ctx: SeedContext,
    i: int,
    kind: str,
    photo: int,
    crop: uuid.UUID,
    payload: str,
    *,
    op: str | None = None,
) -> tuple[Any, ...]:
    """A human claim on item ``i``; ``op`` names the kind whose operation it belongs to (default its own)."""
    return (
        ctx.project, 'human', 'ch2-seed', wire_id(ctx.slug, f'op-{op or kind}', i), kind, 'item',
        photo, crop, BOX, 1, payload,
    )  # fmt: skip


def core_analysers(conn: Any) -> tuple[int, int]:
    """The two detector analysers the seed's detections name (half of the items each)."""
    return (_analyser(conn, _primary_name()), _analyser(conn, 'ch2-second'))


def write_item_rows(
    conn: Any,
    detections: Sequence[tuple[Any, ...]],
    opinions: Sequence[tuple[Any, ...]],
    claims: Sequence[tuple[Any, ...]],
) -> None:
    """The rows :func:`item_rows` made, by ``COPY``."""
    copy_rows(
        conn, 'detections',
        ('project_id', 'photo_key', 'item_key', 'analyser_id', 'bbox', 'class_name', 'confidence'),
        detections,
    )  # fmt: skip
    copy_rows(
        conn, 'class_opinions',
        ('item_key', 'project_id', 'source', 'analyser_id', 'class_name', 'class_id_hint', 'outcome',
         'confidence'),
        opinions,
    )  # fmt: skip
    copy_rows(
        conn, 'claims',
        ('project_id', 'actor_kind', 'actor', 'op_id', 'kind', 'subject_kind', 'photo_key',
         'subject_crop_id', 'subject_bbox', 'subject_frame', 'payload'),
        claims,
    )  # fmt: skip


def seed_core(ctx: SeedContext) -> None:
    """Photos, items, detections, class opinions, claims and capture rows, in batches."""
    conn = ctx.conn
    analysers = core_analysers(conn)
    last_photo = last_item = 0
    for start in range(0, ctx.rows, BATCH):
        stop = min(start + BATCH, ctx.rows)
        count = stop - start
        copy_rows(
            conn, 'photos',
            ('project_id', 'image_id', 'imohash', 'storage_key', 'size_bytes', 'width', 'height',
             'frame', 'decode_route', 'source', 'ingest_run_tag', 'created_at'),
            _photo_rows(ctx, start, stop),
        )  # fmt: skip
        photos = _keys_after(conn, 'photos', 'photo_key', ctx.project, last_photo, count)
        last_photo = photos[-1]
        copy_rows(
            conn, 'items', ('project_id', 'photo_key', 'crop_id'),
            (
                (ctx.project, p, wire_id(ctx.slug, 'item', start + n))
                for n, p in enumerate(item_photos(start, photos))
            ),
        )  # fmt: skip
        items = _keys_after(conn, 'items', 'item_key', ctx.project, last_item, count)
        last_item = items[-1]
        ctx.item_keys.extend(items)
        det, opn, clm = item_rows(ctx, start, item_photos(start, photos), items, analysers)
        cap = capture_rows(ctx, start, photos, analysers[0])
        write_item_rows(conn, det, opn, clm)
        copy_rows(
            conn, 'photo_capture',
            ('photo_key', 'project_id', 'analyser_id', 'taken_local', 'taken_utc', 'exif_status',
             'has_location', 'lat', 'lon'),
            cap,
        )  # fmt: skip
        conn.commit()
        sys.stderr.write(f'seeded {stop}/{ctx.rows}\n')


def _primary_name() -> str:
    from src.config.ingest_profiles import ingest_primary_name

    return ingest_primary_name()


def random_pool(dim: int) -> list[str]:
    """The gate's pool of :data:`VECTOR_POOL` distinct random vectors, as ``halfvec`` literals."""
    rng = random.Random(7)
    return ['[' + ','.join(f'{rng.uniform(-1, 1):.4f}' for _ in range(dim)) + ']'
            for _ in range(VECTOR_POOL)]  # fmt: skip


def seed_space(
    ctx: SeedContext, *, target: str, subject_keys: Sequence[int], vectors: Iterable[str]
) -> str:
    """One embedding space of the project (``target`` ``item`` or ``box``, key :data:`SPACE_KEY`), its
    vector table and one vector per key of ``subject_keys`` (``vectors`` gives them in the same order).
    The model version row is made once per project. The qualified table name."""
    from src.config.database import DatabaseSettings
    from src.db import vector_ddl
    from src.domain.embedding_spaces import Target

    conn = ctx.conn
    model_key = f'ch2seed{ctx.project.hex[:12]}'
    found = conn.execute(
        'SELECT id FROM embedding_model_versions WHERE model_key = %s AND version = 1', (model_key,)
    ).fetchone()
    model = (
        found[0]
        if found
        else conn.execute(
            'INSERT INTO embedding_model_versions (model_key, version, modalities, native_dim, distance, '
            'input_spec, input_spec_sha256, weights_ref, weights_sha256, precision, triton_image_model, '
            "triton_text_model, licence, status, created_by) VALUES (%s, 1, ARRAY['image', 'text'], %s, "
            "'cosine', '{}', 'sha', 'hf:x@y', 'w', 'fp16', 'img', 'txt', 'apache-2.0', 'available', 'ch2-gate') "
            'RETURNING id',
            (model_key, ctx.vector_dim),
        ).fetchone()[0]
    )
    code = vector_ddl.TARGET_CODES[Target(target)]
    conn.execute(
        'INSERT INTO embedding_spaces (project_id, space_key, model_version_id, target, dim, role, status, '
        'vector_field, vector_table, vector_index, created_by) SELECT %s, %s, %s, %s, %s, '
        "'primary', 'ready', t.name, t.name, '{}', 'ch2-gate' FROM (SELECT 'vec.v' || lock_key || "
        "'_' || %s || '_' || %s AS name FROM projects WHERE id = %s) AS t",
        (ctx.project, SPACE_KEY, model, target, ctx.vector_dim, code, SPACE_KEY, ctx.project),
    )
    lock_key = conn.execute(
        'SELECT lock_key FROM projects WHERE id = %s', (ctx.project,)
    ).fetchone()[0]
    app_role = DatabaseSettings.from_env().app_user
    for statement in vector_ddl.create_statements(
        lock_key, target, SPACE_KEY, ctx.vector_dim, app_role=app_role
    ):
        conn.execute(statement)
    table = vector_ddl.qualified(lock_key, target, SPACE_KEY)
    copy_rows(
        conn, table, ('subject_key', 'project_id', 'input_rev', 'embedding'),
        ((key, ctx.project, 0, vector) for key, vector in zip(subject_keys, vectors, strict=True)),
    )  # fmt: skip
    conn.commit()
    return table


def seed_vectors(ctx: SeedContext) -> None:
    """The item space of the gate: one vector per item from the pool of :func:`random_pool`."""
    pool = random_pool(ctx.vector_dim)
    seed_space(
        ctx,
        target='item',
        subject_keys=ctx.item_keys,
        vectors=(pool[n % VECTOR_POOL] for n in range(len(ctx.item_keys))),
    )


BOX_DETECTORS: Final = ('det_a', 'det_b', 'det_c')


def box_state_cycle() -> tuple[str, ...]:
    """The box states the seed cycles through, mostly accepted, with every other state present."""
    from src.config.region_state import RegionStatus

    return (
        'proposed', 'accepted', 'accepted', 'accepted', 'accepted', 'accepted',
        'rejected', 'rejected', 'rejected', RegionStatus.FALSE_POSITIVE.value,
    )  # fmt: skip


def plan_boxes(n: int) -> list[tuple[str, str, str]]:
    """``(box id, state, detector)`` of each region box of item ``n`` (0-based): ``b0`` always, ``b1`` on
    one item in four; states and detectors cycle so every page of every state exists at size."""
    cycle = box_state_cycle()
    count = 2 if n % 4 == 0 else 1
    return [
        (f'b{o}', cycle[(n + o) % len(cycle)], BOX_DETECTORS[(n + o) % 3]) for o in range(count)
    ]


def plan_box_text(n: int) -> str | None:
    """The OCR reading of box ``b0`` of item ``n``: one box in five has one."""
    return f'CH{n:07d}' if n % 5 == 0 else None


def plan_line_text(n: int) -> str | None:
    """The OCR line of item ``n`` (one word, upper case, as its search token is): one item in three."""
    return f'ST{n:07d}' if n % 3 == 0 else None


def seed_region_boxes(ctx: SeedContext) -> None:
    """Region boxes, box readings and OCR lines of the items, in batches (``seed_core`` wrote none).

    ``rebuild_states`` folds the boxes and readings into ``box_state`` and ``txt.item_box_text``. The word
    copy ``txt.item_line_text`` is written here beside the ``text_lines`` it summarises: the product fills
    it through ``txt.put_line_text`` under a project scope, which a bulk load at this size does not need.
    """
    conn = ctx.conn
    analyser = _analyser(conn, 'ch2-second')
    for start in range(0, len(ctx.item_keys), BATCH):
        keys = ctx.item_keys[start : start + BATCH]
        copy_rows(
            conn, 'region_boxes',
            ('project_id', 'item_key', 'box_id', 'analyser_id', 'region_seq', 'bbox', 'state', 'score',
             'detector', 'detector_version', 'source'),
            (
                (ctx.project, key, box_id, analyser, 0, BOX, state, 0.5 + (start + n) % 50 / 100,
                 detector, '1', 'ch2-seed')
                for n, key in enumerate(keys, start)
                for box_id, state, detector in plan_boxes(n)
            ),
        )  # fmt: skip
        b0 = dict(conn.execute(
            "SELECT item_key, box_key FROM region_boxes WHERE project_id = %s AND box_id = 'b0' "
            'AND item_key = ANY(%s)', (ctx.project, keys),
        ).fetchall())  # fmt: skip
        copy_rows(
            conn, 'box_texts', ('box_key', 'project_id', 'reader', 'analyser_id', 'text', 'text_raw'),
            (
                (b0[key], ctx.project, 'ocr', analyser, text, text)
                for n, key in enumerate(keys, start)
                if (text := plan_box_text(n))
            ),
        )  # fmt: skip
        photos = dict(conn.execute(
            'SELECT item_key, photo_key FROM items WHERE project_id = %s AND item_key = ANY(%s)',
            (ctx.project, keys),
        ).fetchall())  # fmt: skip
        lines = [(key, plan_line_text(n)) for n, key in enumerate(keys, start) if plan_line_text(n)]
        copy_rows(
            conn, 'text_lines',
            ('project_id', 'photo_key', 'item_key', 'analyser_id', 'seq', 'text', 'text_raw', 'box_norm'),
            ((ctx.project, photos[key], key, analyser, 0, text, text, BOX) for key, text in lines),
        )  # fmt: skip
        copy_rows(
            conn, 'txt.item_line_text', ('item_key', 'project_id', 'words'),
            ((key, ctx.project, text) for key, text in lines),
        )  # fmt: skip
        conn.commit()
        sys.stderr.write(
            f'region boxes {min(start + BATCH, len(ctx.item_keys))}/{len(ctx.item_keys)}\n'
        )


SEED_FUNCTIONS: Final[tuple[Callable[[SeedContext], None], ...]] = (seed_vectors, seed_region_boxes)
"""Run after :func:`seed_core`, in this order."""


# ---------------------------------------------------------------- derived tables (shared with the rebuild script)


@asynccontextmanager
async def project_session(project: uuid.UUID) -> AsyncIterator[Any]:
    """One transaction in the project's scope (the shape ``rebuild_states`` takes as ``open_session``)."""
    from src.db.session import async_session_factory, project_tx

    async with async_session_factory()() as session, project_tx(session, project):
        yield session


REGION_PROFILE_NAME: Final = 'ch2_text_regions'
REGION_PROFILE_BODY: Final = {
    'region_class_name': 'ch2_region',
    'text_reader': 'ocr',
    'text_charset': '[A-Z0-9]',
    'text_uppercase': True,
    'text_len_min': 2,
    'text_len_max': 10,
}
"""A region profile that reads text: the other fields keep ``DetectionProfile``'s defaults."""


async def activate_region_profile(project: uuid.UUID) -> None:
    """Store and activate a region profile: the fold reads the stored box readings through the active
    profile's text rules and refuses readings without one."""
    from src.db.repos import config as config_repo
    from src.db.session import async_session_factory, project_tx

    async with async_session_factory()() as session, project_tx(session, project):
        doc = await config_repo.save_config(
            session, project_id=project, kind='region_profile', name=REGION_PROFILE_NAME,
            body=dict(REGION_PROFILE_BODY), expected_revision=None,
        )  # fmt: skip
        await config_repo.activate(
            session, project_id=project, axis='detection_profile', config_id=doc.id,
            revision=doc.revision, expected_active=None,
        )  # fmt: skip


async def settle(project: uuid.UUID) -> dict[int, int]:
    """``rebuild_tallies``: the number of keys corrected per summary kind."""
    from src.db.repos.sum_compact import rebuild_tallies
    from src.db.session import async_session_factory

    return await rebuild_tallies(async_session_factory(), project)


def row_counts(conn: Any, project: uuid.UUID) -> dict[str, int]:
    counts = {}
    for table in COUNT_TABLES:
        query = sql.SQL('SELECT count(*) FROM {} WHERE project_id = %s').format(
            sql.Identifier(table)
        )
        counts[table] = conn.execute(query, (project,)).fetchone()[0]
    return counts


async def seed(rows: int, slug: str, vector_dim: int) -> None:
    from src.db.engine import run_with_engine

    with connect_super() as sa:
        conn = raw_of(sa)
        project = make_project(conn, slug)
        conn.commit()
        ctx = SeedContext(conn, project, slug, rows, vector_dim, [])
        seed_core(ctx)
        for function in SEED_FUNCTIONS:
            function(ctx)

    async def derive() -> tuple[Any, dict[int, int]]:
        from ch2_fold_ranges import refold

        await activate_region_profile(project)
        return await refold(project), await settle(project)

    outcome, corrected = await run_with_engine(derive(), 'op-ch2-seed')
    sys.stderr.write(f'rebuild_states: {outcome}\nrebuild_tallies corrected: {corrected}\n')
    with connect_super() as sa:
        sys.stderr.write(json.dumps(row_counts(raw_of(sa), project), indent=2) + '\n')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        'rows',
        nargs='?',
        type=int,
        help='number of photos (1000000 and 10000000 are the gate sizes)',
    )
    parser.add_argument('--project', help='slug of the project to create')
    parser.add_argument(
        '--vector-dim', type=int, default=1024, help='dimension of the vector table (8..4096)'
    )
    parser.add_argument(
        '--list-plan-tests', action='store_true', help='print the validated plan-test list and exit'
    )
    parser.add_argument(
        '--list-seed-tests',
        action='store_true',
        help='print the files of that list which read the seeded project (what the gate runs) and exit',
    )
    args = parser.parse_args(argv)
    try:
        if args.list_plan_tests:
            sys.stdout.write('\n'.join(read_plan_tests()) + '\n')
            return 0
        if args.list_seed_tests:
            sys.stdout.write('\n'.join(seed_readers(read_plan_tests())) + '\n')
            return 0
        slug = require_project(args.project)
        if args.rows is None or args.rows < 1:
            raise GateScriptError('the number of photos is required and at least 1')
        bind_gate_actor('seed the gate rows')
        asyncio.run(seed(args.rows, slug, args.vector_dim))
    except GateScriptError as exc:
        sys.stderr.write(f'error: {exc}\n')
        return 2
    sys.stdout.write(slug + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
