"""Analysers and the analysis ledger (15a section 2.3, R4).

An analyser row is immutable and shared by every project (``analysers`` has no project column): a new
prompt-pack revision or model build is a new row, and a configuration that returns to an earlier
state reuses the earlier row, so the re-run work list is an equality ("the photo's analyser is not
the project's current one, or its state is not ``done``"), never a "below" (15a m2).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cachetools import LRUCache
from sqlalchemy import ARRAY, BigInteger, Text, bindparam, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config.faces import FACE_SPACE_ENCODER, FRAME_ENGINE_FACE_DETECTOR
from src.db.models.analysis import Analyser, AnalysisLedger
from src.db.repos.upserts import upsert_distinct
from src.db.rowcount import rows_affected
from src.db.vector_names import checked_table
from src.domain import colours, face_expressions, focus_grid
from src.domain.derived_keys import RENDITIONS
from src.domain.frame_engine_wire import PROTOCOL_VERSION
from src.domain.quality_signals import EXPOSURE_HIGH, EXPOSURE_LOW, LONG_EDGE
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.frame_engine_wire import ExpressionSpec, FaceSpec, OcrSpec
    from src.domain.training_choice import DetectorRef


def config_sha256(params: Mapping[str, Any]) -> str:
    """The hash of an analyser's parameters: canonical JSON (sorted keys, no spaces), so the same
    configuration always names the same row."""
    canonical = json.dumps(params, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(canonical.encode('ascii')).hexdigest()


_ANALYSER_IDS: LRUCache[tuple[str, str, str, str, str], int] = LRUCache(maxsize=4096)
"""Process cache of committed analyser ids by (database, kind, name, version, ``config_sha256``).

Rows are immutable and never deleted, so a committed id stays right for the life of the database; the
cache is a memo of that fact, not a second source of truth, and every process fills its own. An id a
transaction created itself is not cached until a later transaction reads it back committed."""

_CREATED_HERE = 'analysers_created_here'
"""``Session.info`` key of the identities this transaction inserted: uncommitted, so a rollback would
leave a cached id naming no row."""


def _database_of(session: AsyncSession) -> str:
    return session.get_bind().engine.url.render_as_string(hide_password=True)


async def _analyser_id(session: AsyncSession, identity: Mapping[str, Any]) -> int | None:
    found = (
        await session.execute(
            select(Analyser.analyser_id).where(
                Analyser.kind == identity['kind'],
                Analyser.name == identity['name'],
                Analyser.version == identity['version'],
                Analyser.config_sha256 == identity['config_sha256'],
            )
        )
    ).scalar_one_or_none()
    return None if found is None else int(found)


async def get_or_create_analyser(
    session: AsyncSession,
    *,
    kind: str,
    name: str,
    version: str,
    params: Mapping[str, Any],
    config_ref: Mapping[str, Any] | None = None,
) -> int:
    """The ``analyser_id`` of (kind, name, version, configuration), created when absent.

    A process that has read the id committed answers from memory. Otherwise one ``SELECT`` finds it;
    only a miss inserts, so a hit burns no identity value (an ``INSERT ... ON CONFLICT DO NOTHING``
    takes one even when it conflicts). That insert still waits for a concurrent transaction that
    inserted the same identity to commit or abort, so the select that follows sees its row
    (https://www.postgresql.org/docs/18/sql-insert.html, "ON CONFLICT Clause"; READ COMMITTED takes
    a new snapshot per statement).
    """
    digest = config_sha256(params)
    identity = {'kind': kind, 'name': name, 'version': version, 'config_sha256': digest}
    key = (_database_of(session), kind, name, version, digest)
    known = _ANALYSER_IDS.get(key)
    if known is not None:
        return known
    created: set[tuple[str, str, str, str, str]] = session.sync_session.info.setdefault(
        _CREATED_HERE, set()
    )
    found = await _analyser_id(session, identity)
    if found is None:
        inserted = (
            await session.execute(
                pg_insert(Analyser)
                .values({**identity, 'config_ref': dict(config_ref or {})})
                .on_conflict_do_nothing(constraint='uq_analysers_identity')
                .returning(Analyser.analyser_id)
            )
        ).scalar_one_or_none()
        if inserted is not None:
            created.add(key)
            return int(inserted)
        found = await _analyser_id(session, identity)
    if found is None:
        msg = f'analyser {kind}/{name}/{version} conflicted on insert but is not readable'
        raise RuntimeError(msg)
    if key not in created:
        _ANALYSER_IDS[key] = found
    return found


_DETECTOR_IDS = text(
    'SELECT a.analyser_id, a.name, a.version FROM analysers a '
    "WHERE a.kind = 'detector' AND (a.name, a.version) IN "
    '(SELECT n, v FROM unnest(CAST(:names AS text[]), CAST(:versions AS text[])) AS t(n, v))'
)


async def detector_analyser_ids(
    session: AsyncSession, refs: Sequence[DetectorRef]
) -> dict[str, tuple[int, ...]]:
    """The analyser ids of each detector in ``refs``, keyed by ``ref.id``, in one statement.

    A detector is a name and a version; every configuration row (``config_sha256``) of it answers,
    because an object of any of them carries that detector. A ref with no analyser is absent from
    the map. The probe reads ``uq_analysers_identity``."""
    if not refs:
        return {}
    wanted = {(ref.name, ref.version): ref.id for ref in refs}
    names, versions = zip(*wanted, strict=True)
    rows = await session.execute(_DETECTOR_IDS, {'names': list(names), 'versions': list(versions)})
    found: dict[str, list[int]] = {}
    for analyser_id, name, version in rows:
        found.setdefault(wanted[(name, version)], []).append(int(analyser_id))
    return {ref_id: tuple(sorted(ids)) for ref_id, ids in found.items()}


RENDITIONS_ANALYSER = 'frame_engine_renditions'


async def renditions_analyser(session: AsyncSession) -> int:
    """The analyser that names the engine's table of renditions (``photo_derivatives.analyser_id``).

    The engine states no renditions version of its own, so the version is its protocol version and
    the sizes and qualities of ``RENDITIONS`` are the parameters: a changed table is a new row."""
    return await get_or_create_analyser(
        session,
        kind='renditions',
        name=RENDITIONS_ANALYSER,
        version=str(PROTOCOL_VERSION),
        params={'renditions': [list(r) for r in RENDITIONS]},
    )


SIGNALS_ANALYSER = 'frame_engine_signals'


async def signals_analyser(session: AsyncSession) -> int:
    """The analyser of the engine's ``signals`` branch (``photo_signals.analyser_id``).

    The engine states no version of the branch, so the version is its protocol version and run R5's
    constants (the long edge of the picture and the grey cuts of the exposure counts) and the
    colour palette with its pick rule (:func:`src.domain.colours.identity`) are the parameters: a
    changed constant is a new row."""
    return await get_or_create_analyser(
        session,
        kind='signals',
        name=SIGNALS_ANALYSER,
        version=str(PROTOCOL_VERSION),
        params={
            'long_edge': LONG_EDGE,
            'grey_low': EXPOSURE_LOW,
            'grey_high': EXPOSURE_HIGH,
            'colours': colours.identity(),
        },
    )


FOCUS_GRID_ANALYSER = 'frame_engine_focus_grid'


async def focus_grid_analyser(session: AsyncSession) -> int:
    """The analyser of the sharpness grid the ``signals`` branch answers (``photo_focus_grids.analyser_id``, the
    ``focus_grid`` ledger row). Its own row, not the signals analyser's: video stills share that one and get no grid.
    The engine's protocol version is its version; the cells of the grid, the variance that stores as 255 and the long
    edge of the picture it is cut from are the parameters, so a changed constant is a new row."""
    return await get_or_create_analyser(
        session,
        kind='focus_grid',
        name=FOCUS_GRID_ANALYSER,
        version=str(PROTOCOL_VERSION),
        params={
            'grid_cols': focus_grid.GRID_COLS,
            'grid_vmax': focus_grid.GRID_VMAX,
            'long_edge': LONG_EDGE,
            'cell': 'laplacian variance of the cell rectangle, edges k * side // n, log scale',
        },
    )


EXPRESSIONS_ANALYSER = 'frame_engine_face_expressions'


async def face_expressions_analyser(session: AsyncSession, spec: ExpressionSpec) -> int:
    """The analyser of the engine's ``expressions`` branch (``photo_face_traits.analyser_id``, the ``face_expressions``
    ledger row). The engine's protocol version is its version; the two models, the smallest face judged, the two cuts
    and the main-face share are the parameters, so a re-registered cut is a new row. The batch is a throughput setting,
    not part of the identity."""
    return await get_or_create_analyser(
        session,
        kind='face_expressions',
        name=EXPRESSIONS_ANALYSER,
        version=str(PROTOCOL_VERSION),
        params={
            'landmarker': spec.landmarker,
            'blendshapes': spec.blendshapes,
            'min_side_px': spec.min_side_px,
            'eyes_closed_cut': face_expressions.EYES_CLOSED_CUT,
            'smile_cut': face_expressions.SMILE_CUT,
            'main_face_share': face_expressions.MAIN_FACE_SHARE,
        },
    )


VIDEO_OBJECTS_TRACKER = 'video_engine'


async def video_object_analyser(session: AsyncSession, model: str) -> int:
    """The analyser of the objects the video engine finds in a video's stills (``video_still_boxes.analyser_id``,
    kind ``video_objects``): the detector model is its name, and the tracker that numbers the boxes is the parameter.
    The row is deployment-wide, so a labeling project that receives the stills names the same row."""
    return await get_or_create_analyser(
        session,
        kind='video_objects',
        name=model,
        version='',
        params={'tracker': VIDEO_OBJECTS_TRACKER},
    )


async def face_detector_analyser(session: AsyncSession, spec: FaceSpec) -> int:
    """The analyser of the engine's ``faces`` and ``face_embed`` branches (``faces.analyser_id``, the
    ``face_detector`` ledger row). The engine's protocol version is its version and the detector,
    recogniser, input size and thresholds of ``spec`` are the parameters: a changed spec is a new
    row. The batch size is a throughput setting, not part of the identity."""
    return await get_or_create_analyser(
        session,
        kind='face_detector',
        name=FRAME_ENGINE_FACE_DETECTOR,
        version=str(PROTOCOL_VERSION),
        params={
            'detector': spec.detector,
            'recogniser': spec.recogniser,
            'input_size': spec.input_size,
            'score_min': spec.score_min,
            'nms': spec.nms,
            'max_faces': spec.max_faces,
        },
    )


def photo_text_params(spec: OcrSpec) -> dict[str, Any]:
    """The parameters of the whole-photo text analyser: every field of ``spec``, but an unused line
    reader, so a plan that does not use it keeps the analyser it had before the field existed."""
    return {k: v for k, v in dataclasses.asdict(spec).items() if k != 'line_reader' or v}


async def photo_text_analyser(session: AsyncSession, spec: OcrSpec) -> int:
    """The analyser of the engine's ``ocr`` branch on a whole photo (``text_lines.analyser_id`` of a
    line with no item): the models and thresholds of ``spec`` are the parameters."""
    return await get_or_create_analyser(
        session,
        kind='text_reader',
        name='frame_engine_photo_text',
        version=str(PROTOCOL_VERSION),
        params=photo_text_params(spec),
    )


#: The cosines of the face grouping (research run R1): a face joins a person automatically at or
#: above ``auto_cosine`` and is offered for review between ``review_cosine`` and it; two persons
#: whose mean face vectors reach ``person_merge_cosine`` are one (the note's centroid pass).
FACE_GROUPING_PARAMS = {'auto_cosine': 0.45, 'review_cosine': 0.30, 'person_merge_cosine': 0.50}
FACE_GROUPING_CONFIG = config_sha256(FACE_GROUPING_PARAMS)
"""The grouping's configuration digest: a full run records it, and a library whose last full run
was made under another one is grouped again (:mod:`src.services.library.people.chain`)."""


async def face_grouping_analyser(session: AsyncSession) -> int:
    """The analyser of the people service's grouping (the ``face_grouping`` ledger row and the person
    edges); the face recogniser is its version, the cosines its parameters."""
    return await get_or_create_analyser(
        session,
        kind='face_grouping',
        name='face_grouping',
        version=FACE_SPACE_ENCODER[0],
        params=FACE_GROUPING_PARAMS,
    )


MEMORIES_ANALYSER = 'library_memories'


async def memories_analyser(
    session: AsyncSession, *, version: str, params: Mapping[str, Any]
) -> int:
    """The analyser of the memories build (``memory_details.analyser_id`` and the memories' member
    edges); the generator's version is its version, the profile numbers it chose with its parameters."""
    return await get_or_create_analyser(
        session, kind='memories', name=MEMORIES_ANALYSER, version=version, params=params
    )


GRAPH_ANALYSER_PREFIX = 'graph.'


async def graph_analyser(
    session: AsyncSession, *, stage: str, version: str, params: Mapping[str, Any]
) -> int:
    """The analyser of one stage of the memories knowledge graph (``entity_relations.analyser_id`` and the
    details of the entities it makes): the stage's version is its version and the profile's ``graph`` numbers
    its parameters, so a bump or a tuned number is a new row and the stage's rows are rewritten."""
    return await get_or_create_analyser(
        session,
        kind='graph',
        name=f'{GRAPH_ANALYSER_PREFIX}{stage}',
        version=version,
        params=params,
    )


SIDECAR_IMPORT_ANALYSER = 'sidecar_import'


async def sidecar_import_analyser(session: AsyncSession) -> int:
    """The analyser of the sidecar edit import (the ``sidecar_import`` ledger row: ``pending`` from the
    ingest's group transaction until the edits are imported). The import has no model or
    configuration, so version and parameters are fixed."""
    return await get_or_create_analyser(
        session, kind='import', name=SIDECAR_IMPORT_ANALYSER, version='1', params={}
    )


GEOCODER = 'geonames_nearest'
GEOCODER_VERSION = '2'


async def geocoder_analyser(session: AsyncSession, dataset_version: str | None = None) -> int:
    """The analyser of the place job (the ``geocoder`` ledger row, ``photo_places.analyser_id``).

    The algorithm (the nearest town of the GeoNames data set within a bound; version 2: else the
    country outline the position lies in) is the version; the
    data set version is the parameter, so a re-loaded data set is a new row and its work list is the
    usual "analyser is not the current one". ``None`` names the row of a photo whose place has not
    been computed yet (the row the position writer leaves pending)."""
    return await get_or_create_analyser(
        session,
        kind='geocoder',
        name=GEOCODER,
        version=GEOCODER_VERSION,
        params={'dataset_version': dataset_version},
    )


@dataclass(frozen=True)
class LedgerEntry:
    photo_key: int
    kind: str
    analyser_id: int
    state: str
    reason: str | None = None


async def record_ledger(
    session: AsyncSession, project_id: uuid.UUID, entries: Sequence[LedgerEntry]
) -> int:
    """Set what has been computed for each photo and analyser kind; an entry that says what the
    ledger already says writes nothing. ``updated_at`` moves only with another column."""
    return await upsert_distinct(
        session,
        AnalysisLedger,
        [
            {
                'photo_key': e.photo_key,
                'project_id': project_id,
                'kind': e.kind,
                'analyser_id': e.analyser_id,
                'state': e.state,
                'reason': e.reason,
            }
            for e in entries
        ],
        key=('photo_key', 'kind'),
        set_extra={'updated_at': func.now()},
    )


_FORGET = text(
    'DELETE FROM analysis_ledger WHERE project_id = :project AND kind = :kind AND photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def forget_ledger(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int], kind: str
) -> int:
    """Delete the ``kind`` ledger rows of ``photo_keys`` (their primary key is ``(photo_key, kind)``): a
    row that does not exist yet is the right state for work that has not started, and the number deleted."""
    if not photo_keys:
        return 0
    result = await session.execute(
        _FORGET, {'project': project_id, 'kind': kind, 'keys': sorted(set(photo_keys))}
    )
    return rows_affected(result)


VIDEO_PLACES_KIND = 'video_track_places'
VIDEO_READS_KIND = 'video_object_reads'
FOLLOW_UP_LEDGER_KINDS = (VIDEO_PLACES_KIND, VIDEO_READS_KIND)
"""The ledger kinds of the video follow-up pass: the time and place of a video's object tracks, and the plates read on
them. Every rewrite of what they describe forgets them."""

_FORGET_KINDS = text(
    'DELETE FROM analysis_ledger WHERE photo_key = ANY(:keys) AND kind = ANY(:kinds)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())), bindparam('kinds', type_=ARRAY(Text())))


async def forget_ledger_kinds(
    session: AsyncSession, photo_keys: Sequence[int], kinds: Sequence[str]
) -> None:
    """Delete the ledger rows of ``kinds`` of ``photo_keys`` in one statement on the primary key
    ``(photo_key, kind)``. For work whose result a rewrite removed: the next pass sees no row."""
    if not photo_keys or not kinds:
        return
    await session.execute(
        _FORGET_KINDS, {'keys': sorted(set(photo_keys)), 'kinds': sorted(set(kinds))}
    )


_CLEAR_STAGE_OFF = text(
    'DELETE FROM analysis_ledger WHERE project_id = :project AND kind = :kind '
    "AND state = 'skipped' AND reason = 'stage_off' AND photo_key = ANY(:keys)"
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def clear_stage_off(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int], kind: str
) -> int:
    """Delete the ``kind`` ledger rows of ``photo_keys`` that say the stage was off (``skipped`` with
    reason ``stage_off``), because the stage ran on those photos now: the right state afterwards is
    "no row". A row of any other state or reason is left alone. Returns the number deleted."""
    if not photo_keys:
        return 0
    result = await session.execute(
        _CLEAR_STAGE_OFF, {'project': project_id, 'kind': kind, 'keys': sorted(set(photo_keys))}
    )
    return rows_affected(result)


_OPEN_OF_IMAGES = text(
    """
    SELECT l.photo_key, p.storage_key
    FROM photos p
    JOIN analysis_ledger l ON l.photo_key = p.photo_key AND l.kind = :kind AND l.state <> 'done'
    WHERE p.project_id = :project AND p.media_kind = 'photo'
      AND p.image_id = ANY(CAST(:ids AS uuid[]))
    ORDER BY l.photo_key
    """
)


async def open_ledger_of_images(
    session: AsyncSession, project_id: uuid.UUID, kind: str, image_ids: Sequence[str]
) -> list[tuple[int, str]]:
    """``(photo_key, storage_key)`` of the photos among the wire ``image_ids`` whose ledger row of ``kind`` is
    not ``done``, in one statement (``uq_photos_image_id``, then ``pk_analysis_ledger``)."""
    if not image_ids:
        return []
    rows = await session.execute(
        _OPEN_OF_IMAGES,
        {'kind': kind, 'project': project_id, 'ids': [str(to_uuid(i)) for i in image_ids]},
    )
    return [(r.photo_key, r.storage_key) for r in rows]


_SETTLE = text(
    """
    UPDATE analysis_ledger SET state = 'done', reason = NULL, updated_at = now()
    WHERE project_id = :project AND kind = :kind AND photo_key = ANY(:keys) AND state <> 'done'
    """
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def settle_ledger(
    session: AsyncSession, project_id: uuid.UUID, kind: str, photo_keys: Sequence[int]
) -> int:
    """Set the open ledger rows of ``kind`` of ``photo_keys`` to ``done`` (one statement on the primary
    key); a photo with no row, or a done one, is left as it is. Returns the rows changed."""
    if not photo_keys:
        return 0
    result = await session.execute(
        _SETTLE, {'project': project_id, 'kind': kind, 'keys': sorted(set(photo_keys))}
    )
    return rows_affected(result)


_WORK_LIST = text(
    """
    SELECT p.photo_key
    FROM photos p
    LEFT JOIN analysis_ledger l ON l.photo_key = p.photo_key AND l.kind = :kind
    WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.photo_key > :after
      AND (l.photo_key IS NULL OR l.analyser_id <> :analyser OR l.state <> 'done')
    ORDER BY p.photo_key
    LIMIT :n
    """
)


_WORK_LIST_DETECTED = text(
    """
    SELECT p.photo_key
    FROM photos p
    LEFT JOIN analysis_ledger l ON l.photo_key = p.photo_key AND l.kind = :kind
    WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.photo_key > :after
      AND (l.photo_key IS NULL OR l.analyser_id <> :analyser OR l.state <> 'done')
      AND NOT EXISTS (
        SELECT 1 FROM analysis_ledger d
        WHERE d.photo_key = p.photo_key AND d.kind = 'detector'
          AND d.state = 'skipped' AND d.reason = 'stage_off')
    ORDER BY p.photo_key
    LIMIT :n
    """
)


async def photos_needing(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    kind: str,
    analyser_id: int,
    after_photo_key: int = 0,
    limit: int = 1000,
    detected_only: bool = False,
) -> list[int]:
    """The next page of the re-run work list of one analyser kind: photos with no ledger row, a row
    of another analyser, or a row that is not ``done``. With ``detected_only`` a photo stored while
    the project's ``detect`` stage was off (its ``detector`` row is ``skipped`` with ``stage_off``) is
    left out: it has no objects to work on, and a pass must not settle it as "nothing found"."""
    rows = await session.execute(
        _WORK_LIST_DETECTED if detected_only else _WORK_LIST,
        {
            'kind': kind,
            'project': project_id,
            'after': after_photo_key,
            'analyser': analyser_id,
            'n': limit,
        },
    )
    return [r.photo_key for r in rows]


def newest_waiting_sql(table: str) -> str:
    """The newest photos of a project that wait on a kind and have a vector in ``table``: the cheap form
    of the work list, for a tick that asks often. A subquery over ``ix_photos_project_photo`` (backward,
    ``:n`` rows), each probed in the vector table and the ledger by primary key, so the cost is bounded
    by ``:n`` however large the library is. A photo with no vector is left out: a build leaves it on
    the work list for good, and counting it would start a build that closes nothing every slot."""
    vec = checked_table(table)
    return (
        'SELECT 1 FROM (SELECT p.photo_key FROM photos p WHERE p.project_id = :project '  # nosec B608  validated name
        "AND p.media_kind = 'photo' "
        'ORDER BY p.photo_key DESC LIMIT :n) newest '
        f'JOIN {vec} v ON v.subject_key = newest.photo_key AND v.project_id = :project '
        'LEFT JOIN analysis_ledger l ON l.photo_key = newest.photo_key AND l.kind = :kind '
        "WHERE l.photo_key IS NULL OR l.analyser_id <> :analyser OR l.state <> 'done' LIMIT 1"
    )


async def newest_photo_waiting(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    vector_table: str,
    kind: str,
    analyser_id: int,
    window: int,
) -> bool:
    """Whether any of the project's ``window`` newest photos with a vector in ``vector_table`` waits on
    the kind (the re-run work list's own test: no ledger row, a row of another analyser, or a row that
    is not ``done``)."""
    row = await session.execute(
        text(newest_waiting_sql(vector_table)),
        {'project': project_id, 'kind': kind, 'analyser': analyser_id, 'n': window},
    )
    return row.first() is not None


# Photos of ``ids`` that ingest run :run stored and that have no ledger row of the kind: the run
# stored them and never queued the step. Plan: ``uq_photos_image_id`` for the photos, the ledger's
# primary key (photo, kind) for the NOT EXISTS.
_RUN_WITHOUT_LEDGER = text(
    """
    SELECT p.image_id AS image_id FROM photos p
    WHERE p.project_id = :project AND p.media_kind = 'photo'
      AND p.image_id = ANY(CAST(:ids AS uuid[])) AND p.ingest_run_tag = :run
      AND NOT EXISTS (SELECT 1 FROM analysis_ledger l
                      WHERE l.photo_key = p.photo_key AND l.kind = :kind)
    ORDER BY p.photo_key
    """
)


async def run_photos_without_ledger(
    session: AsyncSession,
    project_id: uuid.UUID,
    run_tag: str,
    image_ids: Sequence[str],
    *,
    kind: str,
) -> list[str]:
    """Of ``image_ids`` (wire form), the photos stored by ingest run ``run_tag`` that have no ledger
    row of ``kind``, in wire form."""
    if not image_ids:
        return []
    rows = await session.execute(
        _RUN_WITHOUT_LEDGER,
        {
            'project': project_id,
            'run': run_tag,
            'kind': kind,
            'ids': [to_uuid(i) for i in dict.fromkeys(image_ids)],
        },
    )
    return [to_wire(r.image_id) for r in rows]
