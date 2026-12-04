"""The statements of the phone sync marks: trigger functions, triggers, the backfill, the read-time list.

``phone_sync_marks(project_id, kind, key1, key2, wire1, wire2, deleted, sync_xid)`` records, per library,
every photo, album and album member a phone must hear of, at the transaction that last changed it. It is
kept by statement-level ``AFTER`` triggers with transition tables (one event per trigger, ``REFERENCING``
once per kind, none for ``TRUNCATE``; PostgreSQL 18 CREATE TRIGGER), on every table the served fields and
the view rules read, so no writer, cascade or later lane can change what a phone sees without a mark
(chapter 16 INTERFACE section 4, triggers T1 to T10). ``tests/phone/test_marks_cover_view_tables.py``
compiles every rule kind and the tile statement and fails for a table that is neither a trigger table
here nor in :data:`READ_TIME_ONLY`.

A mark is written with ``INSERT ... ON CONFLICT (project_id, kind, key1, key2) DO UPDATE SET sync_xid =
pg_current_xact_id(), deleted = EXCLUDED.deleted`` (PostgreSQL 18 INSERT), in key order, and only for a
photo or album of a ``library`` project that still exists (joined to ``photos`` or ``entities`` and to
``projects``): a cascade from a deleted project or photo writes nothing that the project's own cascade or
the photo's tombstone does not cover. A delete whose subject's wire ids are gone (a membership that
cascades from its photo) turns the existing mark into a tombstone instead: every live membership has a
mark (the backfill, then T6), and the prune removes only tombstones.

The functions are ``SECURITY DEFINER``, owned by the migration role, with ``search_path`` fixed to
``pg_catalog, pg_temp`` and every table schema-qualified (PostgreSQL 18 CREATE FUNCTION, "Writing
SECURITY DEFINER Functions Safely"): the application role writes the subject tables, the function writes
the marks past their forced row-level security. A trigger function cannot be called on its own.

Cost of the ``photos`` UPDATE trigger (0046): ``photos`` is updated often (``checked_at``, ``source_state``), and
the trigger fires once per UPDATE statement, never per row, with the transition tables of that statement.
PostgreSQL 18 CREATE TRIGGER allows neither a ``WHEN`` condition nor a column list (``UPDATE OF``) on a trigger
that uses transition tables, so the trigger cannot be restricted to a content change; the function compares
``content_sha256`` and ``imohash`` of the paired old and new rows by primary key and returns when none differ,
a join of the statement's own rows and no write. That is acceptable: one set-based pass per statement, no
per-row call, and the batch writers update many rows in one statement; a mark is written only for a photo whose
content changed, which is rare.

Lock order (15a section 7): a mark row is the last lock a statement takes (after ``faces``, rank 7), in
key order within the statement.

Documentation: CREATE TRIGGER, transition relations (https://www.postgresql.org/docs/18/sql-createtrigger.html);
trigger functions in PL/pgSQL, ``TG_OP`` and transition tables
(https://www.postgresql.org/docs/18/plpgsql-trigger.html); ``pg_current_xact_id``
(https://www.postgresql.org/docs/18/functions-info.html#FUNCTIONS-PG-SNAPSHOT); INSERT ... ON CONFLICT
(https://www.postgresql.org/docs/18/sql-insert.html); CREATE FUNCTION
(https://www.postgresql.org/docs/18/sql-createfunction.html).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from src.db.models.phone import MARK_ALBUM, MARK_ALBUM_MEMBER, MARK_PHOTO
from src.domain.library_visibility import PERSON_RULE, VIEW_LEVELS


LIBRARY: Final = 'library'
"""The project kind whose photos and albums a phone syncs (``projects.kind``)."""
ALBUM: Final = 'album'
"""The entity kind of an album (``entities.kind``)."""
FACE_WORK: Final = ('face_detector', 'face_grouping')
"""The ledger kinds of the fail-closed ``unprocessed`` test (``library_filter.exclusions._UNPROCESSED``)."""

PHOTO_STATE_SERVED: Final = (
    'taken_local', 'taken_utc', 'favourite', 'pick', 'hidden', 'archived', 'trashed_at', 'title',
    'caption', 'stack_pick_group', 'lat', 'lon', 'media_kind', 'locked',
)  # fmt: skip
"""T1: the ``photo_state`` columns ``photo.v1`` serves or the view rules read. ``lat`` and ``lon`` are read
by the tile's ``location`` badge and by a place rule's box (``op_state_photos_in_box``). ``media_kind``
(chapter 14) is the tile's video mark; ``locked`` (chapter 13) moves a photo into or out of the locked folder, which
the phone must not show."""
CAPTURE_SERVED: Final = (
    'taken_local',
    'taken_utc',
    'offset_minutes',
    'has_location',
    'lat',
    'lon',
    'projection',
)
"""T8: the ``photo_capture`` columns of the capture time, place and kind a photo row reads (chapter 17
appends ``hdr_kind`` here)."""
PLACE_SERVED: Final = (
    'geonames_id',
    'country_code',
    'admin1',
    'admin2',
    'locality',
    'point_gers_id',
)
"""T8: the ``photo_places`` columns of the alt text and of a place rule."""

_VIEW_LEVELS_SQL = ', '.join(f"'{level}'" for level in sorted(VIEW_LEVELS))
_UPSERT = (
    'ON CONFLICT (project_id, kind, key1, key2) DO UPDATE '
    'SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted'
)


@dataclass(frozen=True)
class PhotoSource:
    """A trigger table whose changed rows name photos to mark (``photo``, not deleted).

    ``compared``: the columns (or ``{r}`` expressions) whose change marks on UPDATE, the old and new rows
    paired by ``key``; ``None`` marks every updated row, old and new. ``gate``: the rule subject kind
    without whose enabled hide-level rule in the library the statement marks nothing (one probe of
    ``exclusion_rules`` per statement). ``via_faces``: the rows name faces, whose photo is
    ``faces.photo_key``. ``members``: the album member marks of the photos are bumped too (their
    visibility is the photo's)."""

    group: str
    table: str
    events: tuple[str, ...]
    key: tuple[str, ...]
    compared: tuple[str, ...] | None = None
    gate: str | None = None
    where: str = ''
    inserted_when: str = ''
    via_faces: bool = False
    members: bool = True


PHOTO_SOURCES: Final = (
    PhotoSource('T1', 'photo_state', ('insert', 'update'), ('photo_key',), PHOTO_STATE_SERVED),
    PhotoSource(
        'T3', 'photo_exclusions', ('insert', 'update', 'delete'), ('photo_key', 'rule_key')
    ),
    PhotoSource(
        'T4',
        'face_state',
        ('insert', 'update', 'delete'),
        ('face_key',),
        ('person_entity_key', 'person_state'),
        gate=PERSON_RULE,
        via_faces=True,
    ),
    # a face deleted on its own (a drawn face removed, a face erased) takes its face_state row by cascade,
    # when faces.photo_key can no longer be read from face_state's DELETE trigger
    PhotoSource('T4', 'faces', ('insert', 'delete'), ('face_key',), gate=PERSON_RULE),
    PhotoSource(
        'T7',
        'photo_derivatives',
        ('insert', 'update'),
        ('photo_key',),
        ('thumbhash', 'aspect'),
        members=False,
    ),
    # a video's length on its tile (chapter 14): a changed file's rescan replaces it with no photo_state change
    PhotoSource(
        'T7', 'library_videos', ('insert', 'update'), ('photo_key',), ('duration_s',), members=False
    ),
    PhotoSource(
        'T8', 'photo_capture', ('insert', 'update'), ('photo_key',), CAPTURE_SERVED, members=False
    ),
    PhotoSource(
        'T8',
        'photo_places',
        ('insert', 'update', 'delete'),
        ('photo_key',),
        PLACE_SERVED,
        members=False,
    ),
    PhotoSource(
        'T8',
        'photo_files',
        ('insert', 'update', 'delete'),
        ('photo_key', 'role', 'storage_key'),
        members=False,
    ),
    PhotoSource(
        'T9',
        'analysis_ledger',
        ('insert', 'update'),
        ('photo_key', 'kind'),
        ("({r}.state = 'done')",),
        gate=PERSON_RULE,
        where="{r}.kind IN ('" + "', '".join(FACE_WORK) + "')",
        inserted_when="{r}.state = 'done'",
    ),
    PhotoSource(
        'T10',
        'exclusion_candidates',
        ('insert', 'update', 'delete'),
        ('candidate_key',),
        gate=PERSON_RULE,
    ),
    PhotoSource(
        'T10', 'item_state', ('insert', 'update', 'delete'), ('item_key',), ('class_id',), 'class'
    ),
    PhotoSource(
        'T10', 'photo_search', ('insert', 'update', 'delete'), ('photo_key',), ('doc',), 'text'
    ),
)
"""T1, T3, T4, T7 to T10. A place rule's sources are ``photo_places`` (T8, every change) and
``photo_state.lat``/``lon`` (T1); an album rule's is ``membership_state`` (T6)."""

ALBUM_TABLES: Final = ('photos', 'entity_state', 'entities', 'membership_state')
"""T2 (``photos`` DELETE) and the content trigger (``photos`` UPDATE), T5 (``entity_state`` INSERT/UPDATE, ``entities`` DELETE of an album) and T6
(``membership_state``): their functions are written out below."""

READ_TIME_ONLY: Final = {
    'items': (
        "an item's class is its item_state row (T10), which carries the photo key; an item deleted takes "
        'its item_state row with it by cascade, and that DELETE marks the photo'
    ),
    'video_object_tracks': (
        "a video's object tracks are written once, by the analysis job, one window per transaction; a class "
        'rule that hides the video by them reaches a phone at the daily reconcile (chapter 14, lane L-VOB); '
        'open (coordinator): a trigger here would need a migration, which no lane of the chapter owns'
    ),
    'video_playables': (
        "the preview of a video tile: a preview turning ready sets the tile's preview url and never moves "
        'a photo into or out of the view; a phone reads it at the next page of tiles'
    ),
    'near_dup_runs': (
        "the stack fields of a tile (its size, the photo's stack): a near-duplicate run replaces a "
        "library's stacks at once when it turns current, and never moves a photo into or out of the "
        'view; open (coordinator): the run lane marks the members of a run that turns current'
    ),
    'near_dup_members': 'as near_dup_runs: one run turning current replaces every member at once',
    'near_dup_groups': 'as near_dup_runs: one run turning current replaces every group at once',
}
"""Tables a view rule or the tile statement reads that no trigger watches, each with its reason. The
daily ``op.periodic.phone_marks_reconcile`` (lane L-SF) is the backstop for what a hide rule covers."""


def trigger_tables() -> frozenset[str]:
    """Every table a marking trigger watches."""
    return frozenset({s.table for s in PHOTO_SOURCES} | set(ALBUM_TABLES))


def function_name(table: str) -> str:
    return f'phone_marks_{table}'


# --- the statements every photo source shares (over the local array ``v_keys``) --------------------

_MARK_PHOTOS = f"""
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT p.project_id, {MARK_PHOTO}, p.photo_key, 0, p.image_id, NULL, false
    FROM public.photos p JOIN public.projects pr ON pr.id = p.project_id AND pr.kind = '{LIBRARY}'
    WHERE p.photo_key = ANY(v_keys)
    ORDER BY p.project_id, p.photo_key
    {_UPSERT};"""  # nosec B608  constant fragments of this module, no value
_MARK_MEMBERS = f"""
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id()
    FROM public.photos p
    WHERE p.photo_key = ANY(v_keys) AND m.project_id = p.project_id AND m.kind = {MARK_ALBUM_MEMBER}
      AND m.key2 = p.photo_key AND NOT m.deleted;"""  # nosec B608  constant fragments of this module, no value


def _gate(kind: str, rows: str) -> str:
    """Leave the statement unmarked unless a library it touched has an enabled hide-level rule of
    ``kind``: one probe of ``exclusion_rules`` per statement."""
    return f"""
      IF NOT EXISTS (SELECT 1 FROM public.exclusion_rules r
                     WHERE r.project_id IN (SELECT t.project_id FROM {rows} t)
                       AND r.enabled AND r.subject_kind = '{kind}' AND r.level IN ({_VIEW_LEVELS_SQL})) THEN
        RETURN NULL;
      END IF;"""  # nosec B608  constant fragments of this module, no value


def _filtered(source: PhotoSource, rows: str, extra: str = '') -> str:
    tests = [t.format(r='t') for t in (source.where, extra) if t]
    where = f' WHERE {" AND ".join(tests)}' if tests else ''
    return f'(SELECT t.* FROM {rows} t{where})'  # nosec B608  constant fragments of this module, no value


def _changed(source: PhotoSource) -> str:
    """The rows of an UPDATE that change what a phone sees, as a relation of new rows."""
    if source.compared is None:
        return '(SELECT t.* FROM new_rows t UNION ALL SELECT t.* FROM old_rows t)'
    pair = ' AND '.join(f'n.{c} = o.{c}' for c in source.key)

    def side(alias: str) -> str:
        return ', '.join(
            c.format(r=alias) if '{r}' in c else f'{alias}.{c}' for c in source.compared or ()
        )

    return (
        f'(SELECT n.* FROM new_rows n JOIN old_rows o ON {pair} '  # nosec B608  constant fragments of this module, no value
        f'WHERE ROW({side("n")}) IS DISTINCT FROM ROW({side("o")}))'
    )


def _keys(source: PhotoSource, relation: str) -> str:
    if source.via_faces:
        return (
            'SELECT array_agg(DISTINCT f.photo_key ORDER BY f.photo_key) INTO v_keys '  # nosec B608  constant fragments of this module, no value
            f'FROM public.faces f WHERE f.face_key IN (SELECT t.face_key FROM {relation} t);'
        )
    return (
        'SELECT array_agg(DISTINCT t.photo_key ORDER BY t.photo_key) INTO v_keys '  # nosec B608  constant fragments of this module, no value
        f'FROM {relation} t;'
    )


def _branch(source: PhotoSource, event: str) -> str:
    if event == 'insert':
        gated, relation = 'new_rows', _filtered(source, 'new_rows', source.inserted_when)
    elif event == 'delete':
        gated, relation = 'old_rows', _filtered(source, 'old_rows')
    else:
        gated, relation = 'new_rows', _filtered(source, _changed(source))
    gate = _gate(source.gate, gated) if source.gate else ''
    return f'{gate}\n      {_keys(source, relation)}'


_HEAD = """
CREATE FUNCTION public.{name}() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  DECLARE
    v_keys bigint[];
  BEGIN
{body}
    RETURN NULL;
  END $$
"""


def _photo_function(source: PhotoSource) -> str:
    branches = [
        f"    {'IF' if i == 0 else 'ELSIF'} TG_OP = '{event.upper()}' THEN{_branch(source, event)}"
        for i, event in enumerate(source.events)
    ]
    marks = _MARK_PHOTOS + (_MARK_MEMBERS if source.members else '')
    body = (
        '\n'.join(branches)
        + '\n    END IF;\n    IF v_keys IS NULL THEN\n      RETURN NULL;\n    END IF;'
        + marks
    )
    return _HEAD.format(name=function_name(source.table), body=body)


# --- T2, T5, T6 -------------------------------------------------------------------------------------

_PHOTOS_DELETE = f"""
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT t.project_id, {MARK_PHOTO}, t.photo_key, 0, t.image_id, NULL, true
    FROM old_rows t JOIN public.projects pr ON pr.id = t.project_id AND pr.kind = '{LIBRARY}'
    ORDER BY t.project_id, t.photo_key
    {_UPSERT};
    UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id(), deleted = true
    FROM old_rows t
    WHERE m.project_id = t.project_id AND m.kind = {MARK_ALBUM_MEMBER} AND m.key2 = t.photo_key
      AND NOT m.deleted;"""  # nosec B608  constant fragments of this module, no value
_PHOTOS_CONTENT = f"""
      SELECT array_agg(DISTINCT n.photo_key ORDER BY n.photo_key) INTO v_keys
      FROM new_rows n JOIN old_rows o ON o.photo_key = n.photo_key
      WHERE ROW(n.content_sha256, n.imohash) IS DISTINCT FROM ROW(o.content_sha256, o.imohash);
      IF v_keys IS NULL THEN
        RETURN NULL;
      END IF;{_MARK_PHOTOS}"""  # nosec B608  constant fragments of this module, no value
PHOTOS_FUNCTION: Final = _HEAD.format(
    name=function_name('photos'),
    body=f"    IF TG_OP = 'UPDATE' THEN{_PHOTOS_CONTENT}\n    ELSE{_PHOTOS_DELETE}\n    END IF;",
)
"""T2 and the content trigger: a photo deleted becomes a tombstone (and its album members with it); a photo
whose ``content_sha256`` or ``imohash`` changed (an edit in place keeps the photo and its id) is marked, so the
phone reads its row, whose ``content_etag`` differs, and downloads the files again
(``docs/design/changed_file_same_photo_plan.md`` section 4, item 7). An UPDATE that leaves both unchanged
marks nothing. PostgreSQL allows no column list on a trigger with transition tables, so the comparison is here."""
_ALBUM_STATE = f"""
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT e.project_id, {MARK_ALBUM}, e.entity_key, 0, e.entity_id, NULL, false
    FROM public.entities e JOIN public.projects pr ON pr.id = e.project_id AND pr.kind = '{LIBRARY}'
    WHERE e.kind = '{ALBUM}' AND e.entity_key IN (SELECT t.entity_key FROM new_rows t WHERE t.kind = '{ALBUM}')
    ORDER BY e.project_id, e.entity_key
    {_UPSERT};"""  # nosec B608  constant fragments of this module, no value
_ALBUM_DELETE = f"""
    INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
    SELECT t.project_id, {MARK_ALBUM}, t.entity_key, 0, t.entity_id, NULL, true
    FROM old_rows t JOIN public.projects pr ON pr.id = t.project_id AND pr.kind = '{LIBRARY}'
    WHERE t.kind = '{ALBUM}'
    ORDER BY t.project_id, t.entity_key
    {_UPSERT};"""  # nosec B608  constant fragments of this module, no value
_ALBUM_RULE_PHOTOS = f"""
      IF EXISTS (SELECT 1 FROM public.exclusion_rules r
                 WHERE r.project_id IN (SELECT t.project_id FROM {{rows}} t)
                   AND r.enabled AND r.subject_kind = '{ALBUM}' AND r.level IN ({_VIEW_LEVELS_SQL})) THEN
        SELECT array_agg(DISTINCT t.subject_key ORDER BY t.subject_key) INTO v_keys FROM {{rows}} t
        WHERE t.subject_kind = 'photo' AND EXISTS (
          SELECT 1 FROM public.exclusion_rules r
          WHERE r.project_id = t.project_id AND r.enabled AND r.subject_kind = '{ALBUM}'
            AND r.level IN ({_VIEW_LEVELS_SQL}) AND (r.subject ->> 'entity_key')::bigint = t.entity_key);
      END IF;"""  # nosec B608  constant fragments of this module, no value
_MEMBERS_DELETE = f"""
      UPDATE public.phone_sync_marks m SET sync_xid = pg_current_xact_id(), deleted = true
      FROM old_rows t
      WHERE t.subject_kind = 'photo' AND m.project_id = t.project_id AND m.kind = {MARK_ALBUM_MEMBER}
        AND m.key1 = t.entity_key AND m.key2 = t.subject_key AND NOT m.deleted;"""  # nosec B608  constant fragments of this module, no value
_MEMBERS_UPSERT = f"""
      INSERT INTO public.phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted)
      SELECT t.project_id, {MARK_ALBUM_MEMBER}, t.entity_key, t.subject_key, e.entity_id, p.image_id, false
      FROM new_rows t
      JOIN public.entities e ON e.entity_key = t.entity_key AND e.kind = '{ALBUM}'
      JOIN public.photos p ON p.photo_key = t.subject_key
      JOIN public.projects pr ON pr.id = t.project_id AND pr.kind = '{LIBRARY}'
      WHERE t.subject_kind = 'photo'
      ORDER BY t.project_id, t.entity_key, t.subject_key
      {_UPSERT};"""  # nosec B608  constant fragments of this module, no value
_MEMBERSHIP_BODY = (
    "    IF TG_OP = 'DELETE' THEN"
    + _MEMBERS_DELETE
    + _ALBUM_RULE_PHOTOS.format(rows='old_rows')
    + '\n    ELSE'
    + _MEMBERS_UPSERT
    + _ALBUM_RULE_PHOTOS.format(rows='new_rows')
    + '\n    END IF;\n    IF v_keys IS NULL THEN\n      RETURN NULL;\n    END IF;'
    + _MARK_PHOTOS
    + _MARK_MEMBERS
)

FUNCTIONS: Final = (
    *(_photo_function(s) for s in PHOTO_SOURCES),
    PHOTOS_FUNCTION,
    _HEAD.format(name=function_name('entity_state'), body=_ALBUM_STATE),
    _HEAD.format(name=function_name('entities'), body=_ALBUM_DELETE),
    _HEAD.format(name=function_name('membership_state'), body=_MEMBERSHIP_BODY),
)
"""One function per trigger table, made before its triggers."""

_EVENTS: Final = {
    'insert': ('INSERT', 'REFERENCING NEW TABLE AS new_rows'),
    'update': ('UPDATE', 'REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows'),
    'delete': ('DELETE', 'REFERENCING OLD TABLE AS old_rows'),
}
TRIGGERS: Final[tuple[tuple[str, str], ...]] = (
    *((s.table, e) for s in PHOTO_SOURCES for e in s.events),
    ('photos', 'update'),
    ('photos', 'delete'),
    ('entity_state', 'insert'),
    ('entity_state', 'update'),
    ('entities', 'delete'),
    ('membership_state', 'insert'),
    ('membership_state', 'update'),
    ('membership_state', 'delete'),
)
"""Every ``(table, event)`` a marking trigger fires on, one event per trigger."""


def trigger_name(event: str) -> str:
    return f'phone_marks_{event}'


def trigger_statement(table: str, event: str) -> str:
    verb, referencing = _EVENTS[event]
    return (
        f'CREATE TRIGGER {trigger_name(event)} AFTER {verb} ON {table} {referencing} '
        f'FOR EACH STATEMENT EXECUTE FUNCTION public.{function_name(table)}()'
    )


TRIGGER_STATEMENTS: Final = tuple(trigger_statement(t, e) for t, e in TRIGGERS)
DROP_TRIGGERS: Final = tuple(
    f'DROP TRIGGER IF EXISTS {trigger_name(e)} ON {t}' for t, e in TRIGGERS
)
"""``IF EXISTS``: revision 0039 renders this module, so its downgrade also names a trigger a later revision
made and already dropped on its own downgrade (0046, ``phone_marks_update`` on ``photos``)."""
DROP_FUNCTIONS: Final = tuple(
    f'DROP FUNCTION public.{function_name(t)}()' for t in dict.fromkeys(t for t, _ in TRIGGERS)
)

# --- the backfill: every existing photo, album and album member of a library, once ------------------

BACKFILL: Final = (
    (
        'INSERT INTO phone_sync_marks (project_id, kind, key1, key2, wire1, wire2, deleted) '  # nosec B608  constant fragments of this module, no value
        f'SELECT p.project_id, {MARK_PHOTO}, p.photo_key, 0, p.image_id, NULL, false FROM photos p '
        f"JOIN projects pr ON pr.id = p.project_id AND pr.kind = '{LIBRARY}' "
        'ORDER BY p.project_id, p.photo_key'
    ),
    (
        'INSERT INTO phone_sync_marks (project_id, kind, key1, key2, wire1, wire2, deleted) '  # nosec B608  constant fragments of this module, no value
        f'SELECT e.project_id, {MARK_ALBUM}, e.entity_key, 0, e.entity_id, NULL, false FROM entities e '
        f"JOIN projects pr ON pr.id = e.project_id AND pr.kind = '{LIBRARY}' "
        f"WHERE e.kind = '{ALBUM}' ORDER BY e.project_id, e.entity_key"
    ),
    (
        'INSERT INTO phone_sync_marks (project_id, kind, key1, key2, wire1, wire2, deleted) '  # nosec B608  constant fragments of this module, no value
        f'SELECT ms.project_id, {MARK_ALBUM_MEMBER}, ms.entity_key, ms.subject_key, e.entity_id, '
        'p.image_id, false FROM membership_state ms '
        f"JOIN entities e ON e.entity_key = ms.entity_key AND e.kind = '{ALBUM}' "
        'JOIN photos p ON p.photo_key = ms.subject_key '
        f"JOIN projects pr ON pr.id = ms.project_id AND pr.kind = '{LIBRARY}' "
        "WHERE ms.subject_kind = 'photo' ORDER BY ms.project_id, ms.entity_key, ms.subject_key"
    ),
)
"""Run in the revision's transaction right after the triggers: ``CREATE TRIGGER`` blocks writers of the
table until the commit, so nothing is missed or marked twice (the rule of ``0019g``)."""
