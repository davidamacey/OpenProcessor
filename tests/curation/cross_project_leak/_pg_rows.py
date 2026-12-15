"""PostgreSQL rows (a job, a near-duplicate run and group, and the record of photos and items)
seeded per project, so the read routes that answer from the database get ids that exist."""

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING, Any

import psycopg

from curation.cross_project_leak._pg_world import finished_job, seed_world
from curation.cross_project_leak._record_world import seed_record


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def _one(cursor: Any) -> Any:
    row = cursor.fetchone()
    assert row is not None
    return row[0]


def seed_flat_rows(conn: Any, project: uuid.UUID, slug: str) -> None:
    """One row of a few tables no route of the sweep fills, so row-level security has foreign rows
    to hide there too: an erased-original tombstone, an orphan file, a state document, an
    erasure job, the calendar's tables, a print document and chapter 14's and 16's tables (the lanes add such
    tables; without rows an empty table proves nothing)."""
    conn.execute(
        'INSERT INTO erased_originals (project_id, content_sha256, size_bytes) VALUES (%s, %s, 10)',
        (project, hashlib.sha256(slug.encode()).digest()),
    )
    conn.execute(
        "INSERT INTO orphan_files (project_id, role, storage_key, size_bytes) VALUES (%s, 'sidecar', %s, 1)",
        (project, f'source/{slug}/orphan.xmp'),
    )
    conn.execute(
        "INSERT INTO project_state (project_id, key, value) VALUES (%s, 'cluster_refresh', '{}')",
        (project,),
    )
    conn.execute(
        "INSERT INTO erasure_jobs (project_id, subject_kind, state) VALUES (%s, 'project', 'done')",
        (project,),
    )
    _seed_calendar(conn, project)
    _seed_prints(conn, project)
    _seed_phone(conn, project)
    _seed_video(conn, project)
    _seed_graph(conn, project)
    _seed_culling(conn, project)
    _seed_camera_clocks(conn, project)


def _seed_graph(conn: Any, project: uuid.UUID) -> None:
    """The knowledge graph's four tables (revision 0051): a person present at an event, a frequent place, a
    social group and a holiday, each with its details row (no route of the sweep fills them)."""
    conn.execute(  # an analyser row is immutable and shared by the projects: the first insert stays
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('graph', 'graph.sweep', '1', %s) "
        'ON CONFLICT DO NOTHING',
        ('b' * 64,),
    )
    analyser = _one(conn.execute("SELECT analyser_id FROM analysers WHERE name = 'graph.sweep'"))
    keys = {
        kind: _one(
            conn.execute(
                'INSERT INTO entities (project_id, kind, analyser_id, machine_name) '
                'VALUES (%s, %s, %s, %s) RETURNING entity_key',
                (project, kind, analyser, f'sweep {kind}'),
            )
        )
        for kind in ('person', 'event', 'frequent_place', 'social_group', 'holiday')
    }
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, analyser_id, built_on) '
        "VALUES (%s, %s, 'present_at', %s, 0.5, %s, current_date)",
        (project, keys['person'], keys['event'], analyser),
    )
    conn.execute(
        'INSERT INTO place_details (entity_key, project_id, analyser_id, place_kind, source) '
        "VALUES (%s, %s, %s, 'frequent', 'inferred')",
        (keys['frequent_place'], project, analyser),
    )
    conn.execute(
        'INSERT INTO group_details (entity_key, project_id, analyser_id, member_count, n_gatherings, n_days, level) '
        'VALUES (%s, %s, %s, 3, 2, 2, 1)',
        (keys['social_group'], project, analyser),
    )
    conn.execute(
        'INSERT INTO holiday_details (entity_key, project_id, analyser_id, holiday_key, country_code) '
        "VALUES (%s, %s, %s, 'holiday:US:sweep', 'US')",
        (keys['holiday'], project, analyser),
    )


def _seed_culling(conn: Any, project: uuid.UUID) -> None:
    """The face counts and the focus grid of the project's first photo (revision 0085; the expressions and signals
    stages of the engine fill them, no route of the sweep does)."""
    photo = _one(
        conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
            (project,),
        )
    )
    analysers = {}
    for kind in ('face_expressions', 'focus_grid'):
        conn.execute(  # an analyser row is immutable and shared by the projects: the first insert stays
            'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
            'ON CONFLICT DO NOTHING',
            (kind, f'{kind}.sweep', '1', 'c' * 64),
        )
        analysers[kind] = _one(
            conn.execute('SELECT analyser_id FROM analysers WHERE name = %s', (f'{kind}.sweep',))
        )
    conn.execute(
        'INSERT INTO photo_face_traits (photo_key, project_id, analyser_id, judged_faces, closed_faces, '
        'smiling_faces) VALUES (%s, %s, %s, 2, 1, 1)',
        (photo, project, analysers['face_expressions']),
    )
    conn.execute(
        'INSERT INTO photo_focus_grids (photo_key, project_id, analyser_id, cols, rows, grid) '
        'VALUES (%s, %s, %s, 2, 2, %s)',
        (photo, project, analysers['focus_grid'], b'\x00\x40\x80\xff'),
    )
    conn.execute(
        'INSERT INTO photo_machine_captions (project_id, photo_key, text, model_label) '
        'VALUES (%s, %s, %s, %s)',
        (project, photo, 'a dog on a beach', 'sweep-model'),
    )


def _seed_camera_clocks(conn: Any, project: uuid.UUID) -> None:
    """A clock of one camera body (revision 0087; the camera routes are proven apart, the sweep's world holds no body)."""
    conn.execute(
        'INSERT INTO camera_clocks (project_id, camera_key, offset_seconds, created_by) '
        'VALUES (%s, %s, 192, %s)',
        (project, 'serial:SWEEP0001', 'sweep'),
    )


def _seed_phone(conn: Any, project: uuid.UUID) -> None:
    """A paired phone and the floor of the sync marks pruned (chapter 16's library tables that no route of
    the sweep fills; the marks themselves are written by the triggers of the library's own photos)."""
    conn.execute(
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, gen_random_uuid(), gen_random_uuid(), 'Sweep phone', 'ios', '26.1', '1.0')",
        (project,),
    )
    conn.execute(
        "INSERT INTO phone_sync_floors (project_id, pruned_below) VALUES (%s, '1'::xid8) "
        'ON CONFLICT DO NOTHING',
        (project,),
    )


def _seed_video(conn: Any, project: uuid.UUID) -> None:
    """The analysis of the project's first photo as a video: a caption track, an object track and a
    highlight (chapter 14's tables; a video is a photo, so any photo can carry them)."""
    photo = _one(
        conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
            (project,),
        )
    )
    conn.execute(
        'INSERT INTO video_captions (project_id, photo_key, source, language, label, vtt_key, cue_count) '
        "VALUES (%s, %s, 'embedded', 'en', 'English', 'derived/vtt/sweep', 1)",
        (project, photo),
    )
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
        "best_t_s, best_box, score, n_frames) VALUES (%s, %s, 1, 'car', 1, 5, 2, '{0.1,0.1,0.5,0.6}', 0.9, 4)",
        (project, photo),
    )
    conn.execute(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no, still_key, still_sha256) '
        "VALUES (%s, %s, 1, 0, 'derived/stills/sweep.jpg', %s)",
        (project, photo, 'a' * 64),
    )
    frame = _one(
        conn.execute('SELECT video_frame_key FROM video_frames WHERE photo_key = %s', (photo,))
    )
    conn.execute(  # an analyser row is immutable and shared by the projects: the first insert stays
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('video_objects', 'sweep.objects', '', %s) "
        'ON CONFLICT DO NOTHING',
        ('c' * 64,),
    )
    objects = _one(conn.execute("SELECT analyser_id FROM analysers WHERE name = 'sweep.objects'"))
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) VALUES (%s, %s, %s, 'object', 0, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9)",
        (project, photo, frame, objects),
    )
    box = _one(
        conn.execute('SELECT still_box_key FROM video_still_boxes WHERE photo_key = %s', (photo,))
    )
    region = _one(
        conn.execute(  # a plate found inside the vehicle's box, read, and its folded reading
            'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, '
            'track_no, class_name, analyser_id, box, score, parent_still_box_key, text, text_fold, '
            "text_tier) VALUES (%s, %s, %s, 'region', 0, 1, 'plate', %s, '{0.2,0.2,0.3,0.25}', 0.8, "
            "%s, 'AB 123', 'AB123', 'confident') RETURNING still_box_key",
            (project, photo, frame, objects, box),
        )
    )
    conn.execute(
        'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text, text_raw, '
        "confidence, conf_char_min, tier) VALUES (%s, 'ocr', %s, %s, 'AB 123', 'AB 123', 0.9, 0.8, "
        "'confident')",
        (region, project, objects),
    )
    alert = _one(
        conn.execute(  # an alert of that track, its member, and a vehicle the person marked as their own
            'INSERT INTO following_alerts (project_id, identity_kind, cover_still_box_key, first_utc, '
            'last_utc, span_s, path_m, n_sightings, n_episodes, n_places, n_turns, rule_digest) '
            "VALUES (%s, 'text', %s, now(), now(), 0, 0, 1, 1, 1, 0, 'sweep') RETURNING alert_key",
            (project, box),
        )
    )
    conn.execute(
        'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) '
        'VALUES (%s, %s, 1, %s)',
        (alert, photo, project),
    )
    conn.execute(
        "INSERT INTO following_known (project_id, text_fold) VALUES (%s, 'AB123')", (project,)
    )
    conn.execute(
        'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, '
        "box_digest, recipe) VALUES (%s, %s, 'pictures', 1, 'face=show;plate=blur', %s, 1)",
        (project, photo, 'd' * 64),
    )
    conn.execute(
        'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
        "VALUES (%s, %s, 1, 5, 0.5, '{motion}', 'rubric_v1')",
        (project, photo),
    )


def _seed_prints(conn: Any, project: uuid.UUID) -> None:
    """One print document with its first photo as a member and one queued output (chapter 12's three tables)."""
    key = _one(
        conn.execute(
            'INSERT INTO print_documents (project_id, kind, title, source_kind, source_body, profile_id, '
            "page_size_id, options, layout, state, n_photos) VALUES (%s, 'book', 'Sweep book', 'album', "
            "'{}', 'office', 'a4_portrait', '{}', '{}', 'draft', 1) RETURNING print_key",
            (project,),
        )
    )
    conn.execute(
        'INSERT INTO print_members (print_key, photo_key, project_id) SELECT %s, photo_key, project_id '
        'FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
        (key, project),
    )
    conn.execute(
        'INSERT INTO print_outputs (project_id, print_key, layout_revision, media, status) '
        "VALUES (%s, %s, 0, 'pdf', 'queued')",
        (project, key),
    )


def _seed_calendar(conn: Any, project: uuid.UUID) -> None:
    """An account, one calendar, one entry and one match: the calendar tables of the library lane."""
    account = _one(
        conn.execute(
            'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
            "VALUES (%s, 'ics_file', 'sweep.ics', 'active') RETURNING account_key",
            (project,),
        )
    )
    source = _one(
        conn.execute(
            'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
            "VALUES (%s, %s, 'sweep', 'Sweep', 'UTC') RETURNING source_key",
            (project, account),
        )
    )
    entry = _one(
        conn.execute(
            'INSERT INTO calendar_events (project_id, source_key, external_id, summary, time_zone, '
            'event_type, status, visibility, updated_at) '
            "VALUES (%s, %s, 'dinner', 'Dinner', 'UTC', 'default', 'confirmed', 'default', now()) "
            'RETURNING calendar_event_key',
            (project, source),
        )
    )
    event = _one(
        conn.execute(
            "INSERT INTO entities (project_id, kind) VALUES (%s, 'event') RETURNING entity_key",
            (project,),
        )
    )
    conn.execute(
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
        "reasons, state) VALUES (%s, %s, %s, 0.5, '[]', 'suggested')",
        (project, entry, event),
    )


def _profile(conn: Any, project: uuid.UUID) -> tuple[uuid.UUID, int]:
    config_id = _one(
        conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "VALUES (%s, 'near_dup_profile', %s, 1, 'test') RETURNING id",
            (project, f'sweep-{uuid.uuid4().hex[:8]}'),
        )
    )
    conn.execute(
        'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
        "VALUES (%s, 1, '{}', 'x', 'test')",
        (config_id,),
    )
    return config_id, 1


_RUN = (
    'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, algorithm_version, '
    'profile_config_id, profile_revision, finished_at) '
    "VALUES (%s, 'image', 'full', 'current', '{}', 'pe@abc:pe_embedding', 'nd-1', %s, %s, now()) "
    'RETURNING id'
)


def seed_stack(conn: Any, project: uuid.UUID, lineage: uuid.UUID, photos: list[int]) -> uuid.UUID:
    """A current image run holding one group of ``photos`` (photo keys, the first is the group's
    representative) under the lineage id the wire calls the group's id; the run's id."""
    run = _one(conn.execute(_RUN, (project, *_profile(conn, project))))
    group = _one(
        conn.execute(
            'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
            "member_count, min_edge_cosine, min_cosine_to_rep) VALUES (%s, 'dedup', %s, %s, "
            '%s, 1, 1) RETURNING id',
            (run, lineage, photos[0], len(photos)),
        )
    )
    for n, photo in enumerate(photos):  # image level: a member is a photo key
        conn.execute(
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, '
            "is_representative, cosine_to_rep) VALUES (%s, 'dedup', %s, %s, %s, 1)",
            (run, photo, group, n == 0),
        )
    return run


def seed_pg_rows(pg: Any, records: Mapping[str, Any], root: Path) -> dict[str, dict[str, str]]:
    """Per slug: ``job_id``, ``run_id`` and ``group_id`` (the group's lineage, which is what the
    wire calls its id) of rows that belong to that project, and the rows of ``seed_world``."""
    out: dict[str, dict[str, str]] = {}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for slug, record in records.items():
            project = record.id
            photos = seed_record(conn, slug, project, root)
            seed_flat_rows(conn, project, slug)
            lineage = uuid.uuid5(uuid.NAMESPACE_DNS, f'{slug}-near-dup-group')
            run = seed_stack(conn, project, lineage, [photos[1], photos[2]])
            out[slug] = {
                'job_id': str(finished_job(conn, project, 'noop')),
                'run_id': str(run),
                'group_id': str(lineage),
                **seed_world(conn, slug, project, str(root / 'images' / slug)),
            }
    return out
