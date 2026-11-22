"""A photo library at the size a plan test reads it at: one project's rows and another's beside them.

A plan test proves which index a named statement uses on a table of the size the product holds, so
nothing here sets a planner option: the rows are written with ``generate_series`` in one statement per
table, in time order (an append-only table is, and a BRIN index reads blocks by their range), and the
tables are analysed. :func:`library` writes photos, items and ``item_state``; the other writers add one
read table each to a project that has one.
"""

from __future__ import annotations

import uuid
from typing import Any

from _research_seed import make_job, make_project
from _storage_seed import analyser


ROWS = 100_000
NEIGHBOUR_ROWS = 40_000
NEIGHBOUR_PHOTOS = 200_000
"""Bare photos of the neighbour on top of its items, so the project is a minority of the photo table and a
project-keyed index is cheaper than walking the table's own key."""
MINUTES = 3
"""Minutes between two photos: 100,000 photos span seven months, so the last fourteen days are a narrow range."""
RUN_TAG = 'run-1'
PENDING_EVERY = 50
"""One item in this many has a region result still pending (a backlog, not the whole project)."""
GATE_SKIP_EVERY = 40


def library(conn: Any, project: uuid.UUID, rows: int = ROWS) -> None:
    """``rows`` photos, one item each, with ``item_state``; photos oldest first, ``created_at`` rising.

    The client identifier is distinct per photo; one photo in a hundred carries the run tag
    ``RUN_TAG`` (a run is a small part of a project)."""
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, created_at, source_identifier, ingest_run_tag) '
        "SELECT %s, gen_random_uuid(), decode(repeat('00', 16), 'hex'), 'k/' || n, 10, 640, 480, 1, "
        "'gpu', 'test', now() - (%s - n) * %s * interval '1 minute', 'sid-' || n, "
        'CASE WHEN n %% 100 = 0 THEN %s END FROM generate_series(1, %s) AS n ORDER BY n',
        (project, rows, MINUTES, RUN_TAG, rows),
    )
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) '
        'SELECT project_id, photo_key, gen_random_uuid() FROM photos WHERE project_id = %s '
        'ORDER BY photo_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO item_state (item_key, project_id, photo_key, crop_id, bbox, area, rank, '
        'geometry_source, geometry_revision, region_revision, created_at, updated_at) '
        "SELECT i.item_key, i.project_id, i.photo_key, i.crop_id, '{0,0,1,1}', 1, 1, 'detector', 0, 0, "
        'p.created_at, p.created_at FROM items i JOIN photos p USING (photo_key) '
        'WHERE i.project_id = %s ORDER BY i.item_key',
        (project,),
    )


def photos_only(conn: Any, project: uuid.UUID, rows: int, *, spread: bool = False) -> None:
    """``rows`` bare photos of ``project`` (no items), so the photo table holds many projects' rows.

    They are stored now, unless ``spread``: then they arrive in time order, :data:`MINUTES` apart and
    the last one now, as a library's photos do, so a time range is a narrow part of every project."""
    created = "now() - (%s - n) * %s * interval '1 minute'" if spread else 'now()'
    args = (project, rows, MINUTES, rows) if spread else (project, rows)
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source, created_at) SELECT %s, gen_random_uuid(), decode(repeat('00', 16), "
        f"'hex'), 'k/' || n, 10, 640, 480, 1, 'gpu', 'test', {created} FROM generate_series(1, %s) AS n "
        'ORDER BY n',
        args,
    )


def detections_and_results(
    conn: Any, project: uuid.UUID, gate_skip_every: int = GATE_SKIP_EVERY
) -> int:
    """A detection (a proposal name) and a region result for every item of ``project``; one item in
    ``PENDING_EVERY`` is pending, one in ``gate_skip_every`` was skipped by the gate. Returns the analyser."""
    det = analyser(conn)
    conn.execute(
        'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
        "proposal_name, confidence) SELECT project_id, photo_key, item_key, %s, '{0,0,1,1}', 'car', "
        "(ARRAY['car', 'person', 'truck'])[item_key %% 3 + 1], 0.9 FROM items WHERE project_id = %s "
        'ORDER BY item_key',
        (det, project),
    )
    conn.execute(
        'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, gate_skip) '
        "SELECT item_key, project_id, %s, CASE WHEN item_key %% %s = 0 THEN 'pending_detection' "
        "ELSE 'detected' END, CASE WHEN item_key %% %s = 1 THEN 'tier3_hit_rate' END "
        'FROM items WHERE project_id = %s ORDER BY item_key',
        (det, PENDING_EVERY, gate_skip_every, project),
    )
    return det


def boxes(conn: Any, project: uuid.UUID, det: int) -> None:
    """A machine box ``b1`` on every item of ``project``, as ``region_boxes`` and folded ``box_state``."""
    conn.execute(
        'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, '
        "state) SELECT project_id, item_key, 'b1', %s, 1, '{0,0,1,1}', 'proposed' FROM items "
        'WHERE project_id = %s ORDER BY item_key',
        (det, project),
    )
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, box_key, bbox, state, ordinal) '
        "SELECT project_id, item_key, box_id, box_key, bbox, 'accepted', 0 FROM region_boxes "
        'WHERE project_id = %s ORDER BY box_key',
        (project,),
    )


def claims(conn: Any, project: uuid.UUID) -> None:
    """A class claim on every photo of ``project``."""
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_crop_id, subject_bbox, subject_frame) SELECT project_id, 'human', 'api', "
        "'class_set', 'item', photo_key, crop_id, '{0.1,0.1,0.5,0.5}'::real[], 1 FROM items "
        'WHERE project_id = %s ORDER BY item_key',
        (project,),
    )


def captures(conn: Any, project: uuid.UUID, det: int) -> None:
    """A capture row for every photo; one in ten holds a position."""
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, has_location, '
        "lat, lon) SELECT photo_key, project_id, %s, 'ok', photo_key %% 10 = 0, "
        'CASE WHEN photo_key %% 10 = 0 THEN 48.1 END, CASE WHEN photo_key %% 10 = 0 THEN 11.5 END '
        'FROM photos WHERE project_id = %s ORDER BY photo_key',
        (det, project),
    )


def ledger(conn: Any, project: uuid.UUID, det: int, kind: str, open_every: int = 20) -> None:
    """A ledger row of ``kind`` for every photo of ``project``: ``done`` but one photo in ``open_every``,
    which is ``failed`` (a backfill mostly finished)."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, %s, %s, CASE WHEN photo_key %% %s = 0 THEN 'failed' "
        "ELSE 'done' END FROM photos WHERE project_id = %s ORDER BY photo_key",
        (kind, det, open_every, project),
    )


def neighbour(
    conn: Any,
    rows: int = NEIGHBOUR_ROWS,
    *,
    results: bool = False,
    photos: int = 0,
    spread: bool = False,
) -> uuid.UUID:
    """Another project with ``rows`` photos and items, written after the first so the tables hold
    two projects' rows; with ``results`` it has detections and region results as well; ``spread`` ages
    its bare photos as :func:`photos_only` does."""
    other = make_project(conn, f'nb-{uuid.uuid4().hex[:8]}')
    library(conn, other, rows)
    if photos:
        photos_only(conn, other, photos, spread=spread)
    if results:
        det = detections_and_results(conn, other)
        captures(conn, other, det)
    return other


def analyse(conn: Any, *tables: str) -> None:
    for table in tables:
        conn.execute(f'ANALYZE {table}')


IMPORT_EVERY = 250
IMPORTS = 100
"""A library holds many imports of a few hundred photos each: import ``n`` owns the photos whose key is ``n`` modulo ``IMPORT_EVERY`` (400 photos at 100,000), the rest of the library came in other ways."""
HISTORY_RUNS = 2_000
"""Finished runs of other exports, each with a trained model: a deployment keeps the last runs of every project."""


def training_exports(
    conn: Any, project: uuid.UUID, members: int = ROWS, history: int = HISTORY_RUNS
) -> tuple[uuid.UUID, uuid.UUID]:
    """What a trained model of the project saw, written after :func:`library`: one export holding the
    first ``members`` photos, a training run over it and a model of origin ``trained``, plus ``IMPORTS``
    imports of about 400 photos. Returns ``(export id, id of the first import)``.

    The rows are written in SQL, not through the repository writers: the writers insert in batches of
    10,000 through a session, which is the wrong tool for 100,000 rows of a plan seed."""
    export = conn.execute(
        'INSERT INTO dataset_exports (project_id, kind, class_names, manifest_sha256, artifact_prefix, '
        "split_seed) VALUES (%s, 'yolo', '{car}', 'x', 'exports/' || gen_random_uuid(), 1) RETURNING id",
        (project,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO dataset_export_photos (export_id, project_id, photo_key) '
        'SELECT %s, project_id, photo_key FROM photos WHERE project_id = %s '
        'ORDER BY photo_key LIMIT %s',
        (export, project, members),
    )
    job = make_job(conn, project, 'train')
    run = conn.execute(
        'INSERT INTO training_runs (project_id, job_id, dataset_export_id, spec, class_names, family, '
        "base_model, artifact_prefix) VALUES (%s, %s, %s, '{}', '{car}', 'yolo26', 'yolo26n', "
        "'runs/' || gen_random_uuid()) RETURNING id",
        (project, job, export),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO models (project_id, name, version, origin, training_run_id, family, task, labels, '
        "artifact_storage_key, created_by) VALUES (%s, 'cars', 1, 'trained', %s, 'yolo26', 'detect', "
        "'{car}', 'models/cars/1/model.onnx', 'test')",
        (project, run),
    )
    conn.execute(
        'WITH i AS (INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
        "SELECT %(p)s, 'src' || g, 'yolo', '[]', '{}' FROM generate_series(1, %(n)s) g RETURNING id), "
        'numbered AS (SELECT id, row_number() OVER () - 1 AS n FROM i) '
        'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id, label_state) '
        "SELECT p.photo_key, p.project_id, 'import', numbered.id, 'unlabeled' "
        'FROM photos p JOIN numbered ON p.photo_key %% %(every)s = numbered.n '
        'WHERE p.project_id = %(p)s ORDER BY p.photo_key',
        {'p': project, 'n': IMPORTS, 'every': IMPORT_EVERY},
    )
    imported = conn.execute(
        'SELECT import_id FROM photo_provenance WHERE project_id = %s AND photo_key %% %s = 0 LIMIT 1',
        (project, IMPORT_EVERY),
    ).fetchone()[0]
    conn.execute(
        'WITH e AS (INSERT INTO dataset_exports (project_id, kind, class_names, manifest_sha256, '
        "artifact_prefix, split_seed) SELECT %(p)s, 'yolo', '{car}', 'x', 'exports/h' || g, 1 "
        'FROM generate_series(1, %(n)s) g RETURNING id), '
        'j AS (INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
        "SELECT %(p)s, 'train', 'jobs', 'queued', interval '1 hour', 'test' "
        'FROM generate_series(1, %(n)s) RETURNING id), '
        'pairs AS (SELECT e.id AS export_id, j.id AS job_id, e.rn FROM '
        '(SELECT id, row_number() OVER () AS rn FROM e) e JOIN '
        '(SELECT id, row_number() OVER () AS rn FROM j) j USING (rn)), '
        'r AS (INSERT INTO training_runs (project_id, job_id, dataset_export_id, spec, class_names, '
        "family, base_model, artifact_prefix) SELECT %(p)s, job_id, export_id, '{}', '{car}', "
        "'yolo26', 'yolo26n', 'runs/h' || rn FROM pairs RETURNING id, artifact_prefix) "
        'INSERT INTO models (project_id, name, version, origin, training_run_id, family, task, '
        "labels, artifact_storage_key, created_by) SELECT %(p)s, 'hist-' || id, 1, 'trained', id, "
        "'yolo26', 'detect', '{car}', 'models/' || id || '/1/model.onnx', 'test' FROM r",
        {'p': project, 'n': history},
    )
    analyse(
        conn,
        'dataset_exports',
        'dataset_export_photos',
        'training_runs',
        'models',
        'photo_provenance',
    )
    return export, imported


PROBE_EVERY = 3
"""A probe run answers every item but one in this many of a project that was not probed in full."""


def probe_rows(conn: Any, project: uuid.UUID, *, every: int = 1) -> int:
    """A ``probe_predictions`` row for every ``every``-th item of ``project`` (a probe's answers: three
    classes, random entropy, confidence and margin), under one probe analyser. Returns the analyser."""
    probe = analyser(conn, 'probe', 'probe', 'run-1')
    conn.execute(
        'INSERT INTO probe_predictions (item_key, project_id, analyser_id, class_name, '
        'class_id_hint, entropy, confidence, margin) SELECT item_key, project_id, %s, '
        "(ARRAY['car', 'truck', 'bus'])[1 + item_key %% 3], 1, random(), random(), random() "
        'FROM items WHERE project_id = %s AND item_key %% %s = 0 ORDER BY item_key',
        (probe, project, every),
    )
    return probe


def score_rows(conn: Any, project: uuid.UUID) -> int:
    """An ``item_scores`` row of each kind for every item of ``project``, under one analyser per kind.
    Returns the mistakenness analyser."""
    out = 0
    for kind in ('uniqueness', 'mistakenness'):
        scorer = analyser(conn, 'score', kind, 'v1')
        conn.execute(
            'INSERT INTO item_scores (item_key, project_id, kind, analyser_id, score) '
            'SELECT item_key, project_id, %s, %s, random() FROM items WHERE project_id = %s '
            'ORDER BY item_key',
            (kind, scorer, project),
        )
        out = scorer
    return out


def projection_rows(conn: Any, project: uuid.UUID) -> int:
    """An ``item_projections`` row for every item of ``project``, under one projection analyser.
    Returns the analyser."""
    umap = analyser(conn, 'projection', 'umap', 'umap_viz_v1')
    conn.execute(
        'INSERT INTO item_projections (item_key, project_id, analyser_id, x, y) '
        'SELECT item_key, project_id, %s, random() * 20 - 10, random() * 20 - 10 FROM items '
        'WHERE project_id = %s ORDER BY item_key',
        (umap, project),
    )
    return umap
