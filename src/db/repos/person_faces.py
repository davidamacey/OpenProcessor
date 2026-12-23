"""The SQL of the library's people service: faces, persons, their edges and the work list.

Every function takes a session inside ``project_tx`` and never commits. Every read is by set and
names the index it uses (the plans are checked by ``tests/db/test_face_identity_plans.py``). The
lock of a writer of person edges is ``LIBRARY_PERSON_ASSIGN`` on the project's ``lock_key``
(the two-key advisory form, https://www.postgresql.org/docs/18/explicit-locking.html#ADVISORY-LOCKS),
then the faces (rank 7, :func:`src.db.repos.faces.lock_faces`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Integer, Text, bindparam, text

from src.config.advisory_locks import LIBRARY_PERSON_ASSIGN
from src.db.models.gallery import EntityEdge
from src.db.repos.upserts import upsert_distinct
from src.db.repos.video_face_tracks import PEOPLE_VISIBLE, UNHELD_FACES
from src.db.rowcount import rows_affected
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())
FACE = 'face'
GROUPING_KIND = 'face_grouping'
"""The analyser kind of the three analysers below (``analysers.kind``)."""
PLACING = ('face_grouping', 'face_review')
"""The analysers whose edges place a face (:mod:`src.domain.fold_face`); a face holds at most one."""
PROTOTYPE = 'face_prototype'
OWNED = (*PLACING, PROTOTYPE)
OWNING = ('assigned', 'confirmed')
"""The ``face_state.person_state`` values that make a face its person's (``suggested`` does not)."""


@dataclass(frozen=True)
class FaceRow:
    face_key: int
    face_id: str
    photo_key: int
    det_score: float | None
    side_px: int | None
    video_frame_key: int | None = None
    """The frame of a video face; ``None`` for a still's face."""

    @property
    def frame_key(self) -> int:
        """What the one-face-per-person rule keys on: the photo of a still (its keys are positive), the frame
        of a video face (negated, so it never meets a photo key). Two tracks of one person are two frames;
        two faces of one frame are never one person."""
        return self.photo_key if self.video_frame_key is None else -self.video_frame_key


@dataclass(frozen=True)
class FacePerson:
    face_key: int
    person_key: int
    state: str


@dataclass(frozen=True)
class PersonRow:
    entity_key: int
    named: bool
    merged_into: int | None
    curated: bool = False
    """A person hid it, chose its cover, pinned it, gave it a birth date, marked it never to share,
    decided a link of it or linked a birthday to it."""


@dataclass(frozen=True)
class EdgeWrite:
    face_key: int
    person_key: int
    analyser_id: int
    weight: float | None


# The faces the people service sees: a still's faces and the exemplars of video tracks, which alone have a
# face_state row (ix_faces_project_key, its leading project column; face_state by primary key).
_FACES = text(
    'SELECT f.face_key, f.face_id, f.photo_key, f.det_score, f.side_px, f.video_frame_key FROM faces f '  # nosec B608  constant fragment
    f'WHERE f.project_id = :p AND ({PEOPLE_VISIBLE})'
)
# How many faces the project holds, counted up to :cap (ix_faces_project_key, project first): a
# library past the bound is refused without reading all of its rows.
_COUNT_FACES = text(
    'SELECT count(*) FROM (SELECT 1 FROM faces f WHERE f.project_id = :p '  # nosec B608  constant fragment
    f'AND ({PEOPLE_VISIBLE}) LIMIT :cap) AS bounded'
)
# The faces of some photos (ix_faces_photo_key).
_FACES_OF_PHOTOS = text(
    'SELECT f.face_key, f.face_id, f.photo_key, f.det_score, f.side_px, f.video_frame_key FROM faces f '  # nosec B608  constant fragment
    f'WHERE f.project_id = :p AND f.photo_key = ANY(:photos) AND ({PEOPLE_VISIBLE})'
).bindparams(bindparam('photos', type_=_KEYS))
# Some faces by key (pk_faces).
_FACES_BY_KEY = text(
    'SELECT face_key, face_id, photo_key, det_score, side_px, video_frame_key FROM faces '
    'WHERE project_id = :p AND face_key = ANY(:faces)'
).bindparams(bindparam('faces', type_=_KEYS))
# The faces that have a person (ix_face_state_person_entity_key, partial on a person).
_FACE_PEOPLE = text(
    'SELECT face_key, person_entity_key, person_state FROM face_state '
    'WHERE project_id = :p AND person_entity_key IS NOT NULL'
)
# The state of some faces (the face_state primary key).
_PEOPLE_OF_FACES = text(
    'SELECT face_key, person_entity_key, person_state FROM face_state '
    'WHERE project_id = :p AND face_key = ANY(:faces)'
).bindparams(bindparam('faces', type_=_KEYS))
# The persons of the project, named or merged, and whether a person set anything else on them
# (ix_entity_state_list on project and kind; person_details and person_share_optouts by primary key,
# person_links by ix_person_links_person, calendar_events by the index of its person_entity_key). Only a
# person's claim gives a person a cover, so a set cover is never a machine's choice; a person_details row
# holds a pin or a birth date. A link is a person's once decided (a proposal is the match job's), and only
# a person links a birthday entry to a person.
_PERSONS = text(
    'SELECT es.entity_key, es.name IS NOT NULL AS named, es.merged_into, '
    '(es.hidden OR es.cover_photo_key IS NOT NULL OR pd.entity_key IS NOT NULL '
    'OR EXISTS (SELECT 1 FROM person_share_optouts o '
    'WHERE o.project_id = es.project_id AND o.person_entity_key = es.entity_key) '
    'OR EXISTS (SELECT 1 FROM person_links l WHERE l.project_id = es.project_id '
    'AND l.person_entity_key = es.entity_key AND l.decided_at IS NOT NULL) '
    'OR EXISTS (SELECT 1 FROM calendar_events c '
    'WHERE c.project_id = es.project_id AND c.person_entity_key = es.entity_key)) AS curated '
    'FROM entity_state es LEFT JOIN person_details pd ON pd.entity_key = es.entity_key '
    "WHERE es.project_id = :p AND es.kind = 'person'"
)
# A person of the project that is not merged away, if there is one. It is read in the order of
# ix_entity_state_list (project, kind, member_count DESC, entity_key) so that the first row is the first
# index entry and the planner never prices a scan of the table against it (a bare EXISTS looked cheaper
# as a sequential scan on a small table).
_ANY_PERSON = text(
    'SELECT 1 FROM entity_state '
    "WHERE project_id = :p AND kind = 'person' AND merged_into IS NULL "
    'ORDER BY member_count DESC, entity_key LIMIT 1'
)
# The persons whose "forget this person" is running (ix_erasure_jobs_work_left).
_UNDER_FORGET = text(
    'SELECT DISTINCT entity_key FROM erasure_jobs '
    "WHERE project_id = :p AND subject_kind = 'person' AND state = 'running' "
    'AND entity_key IS NOT NULL'
)
# The persons the library's exclusion rules name, enabled or not (at most 200 rules of the project:
# uq_exclusion_rules_rule_id, led by project_id).
_RULE_PERSONS = text(
    "SELECT DISTINCT (subject ->> 'entity_key')::bigint AS entity_key FROM exclusion_rules "
    "WHERE project_id = :p AND subject_kind = 'person'"
)
# The reference faces of every person with each face's state now (ix_entity_edges_subject on
# project and subject kind; the face's state by pk_face_state).
_PROTOTYPES = text(
    """SELECT e.subject_key, e.entity_key, fs.person_entity_key, fs.person_state
FROM entity_edges e
JOIN analysers a ON a.analyser_id = e.analyser_id
JOIN face_state fs ON fs.face_key = e.subject_key
WHERE e.project_id = :p AND e.subject_kind = 'face' AND a.kind = 'face_grouping'
  AND a.name = 'face_prototype'"""
)
# The people service's edges of some faces that the run no longer wants, any version
# (ix_entity_edges_subject).
_DELETE_EDGES = text(
    """DELETE FROM entity_edges e USING analysers a
WHERE e.project_id = :p AND e.subject_kind = 'face' AND e.subject_key = ANY(:faces)
  AND a.analyser_id = e.analyser_id AND a.kind = 'face_grouping' AND a.name = ANY(:names)
  AND (e.subject_key, e.entity_key, e.analyser_id) NOT IN (
    SELECT * FROM unnest(CAST(:keep_face AS bigint[]), CAST(:keep_person AS bigint[]),
                         CAST(:keep_analyser AS integer[])))"""
).bindparams(
    bindparam('faces', type_=_KEYS),
    bindparam('names', type_=ARRAY(Text())),
    bindparam('keep_face', type_=_KEYS),
    bindparam('keep_person', type_=_KEYS),
    bindparam('keep_analyser', type_=ARRAY(Integer())),
)
# The people service's edges of some faces, with the person each names (ix_entity_edges_subject).
_EDGES_OF_FACES = text(
    """SELECT e.subject_key, e.entity_key FROM entity_edges e
JOIN analysers a ON a.analyser_id = e.analyser_id
WHERE e.project_id = :p AND e.subject_kind = 'face' AND e.subject_key = ANY(:faces)
  AND a.kind = 'face_grouping' AND a.name = ANY(:names)"""
).bindparams(bindparam('faces', type_=_KEYS), bindparam('names', type_=ARRAY(Text())))
# The open face_grouping rows (ix_analysis_ledger_open: project, kind, photo; state <> 'done'), less a video
# whose tracks do not exist yet: the tracks job owns its row (pk_photos, then the primary key of
# video_face_tracks) and places the exemplars before it says ``done``. A video's row exists only from the end
# of its analysis, so the open rows are stills and the few videos between that end and their tracks job:
# the unanalysed backlog is never read here.
_PENDING = text(
    "SELECT l.photo_key FROM analysis_ledger l WHERE l.project_id = :p AND l.kind = 'face_grouping' "
    "AND l.state <> 'done' AND l.state = 'pending' AND l.photo_key > :after "
    'AND NOT EXISTS (SELECT 1 FROM photos ph WHERE ph.photo_key = l.photo_key '
    "AND ph.media_kind = 'video' AND NOT EXISTS ("
    'SELECT 1 FROM video_face_tracks vt WHERE vt.photo_key = ph.photo_key)) '
    'ORDER BY l.photo_key LIMIT :n'
)
_OPEN_OF_PHOTOS = text(
    "SELECT photo_key FROM analysis_ledger WHERE project_id = :p AND kind = 'face_grouping' "
    "AND state <> 'done' AND photo_key = ANY(:photos)"
).bindparams(bindparam('photos', type_=_KEYS))
# The newest finished full run's face mark and grouping digest (ix_jobs_project_recent: project, kind, created_at DESC; the
# first finished row ends the walk). A run before the mark existed counts as mark 0.
_LAST_FULL_RUN = text(
    "SELECT COALESCE((result->>'face_key_max')::bigint, 0) AS mark, "
    "result->>'grouping_config' AS config FROM jobs "
    "WHERE project_id = :p AND kind = :kind AND status IN ('completed', 'completed_with_errors') "
    'ORDER BY created_at DESC LIMIT 1'
)
# Faces newer than a mark that no person holds, counted to :cap (``ix_faces_project_key``: the project's
# faces from the mark on, no other project's; the face_state primary key per candidate).
_UNHELD_SINCE = text(
    f'SELECT count(*) FROM (SELECT 1 FROM {UNHELD_FACES} AND f.face_key > :mark '  # nosec B608  constant fragment
    'ORDER BY f.face_key LIMIT :cap) AS bounded'
).bindparams(bindparam('states', type_=ARRAY(Text())))
# A person's faces and their photos (ix_face_state_person_entity_key; faces by primary key).
_PERSON_FACES = text(
    """SELECT fs.face_key, f.photo_key FROM face_state fs JOIN faces f ON f.face_key = fs.face_key
WHERE fs.project_id = :p AND fs.person_entity_key = ANY(:persons)
  AND fs.person_state = ANY(:states)"""
).bindparams(bindparam('persons', type_=_KEYS), bindparam('states', type_=ARRAY(Text())))
_LOCK = text(f'SELECT pg_advisory_xact_lock({LIBRARY_PERSON_ASSIGN}, :k)')  # nosec B608  an int constant
_TRY_LOCK = text(f'SELECT pg_try_advisory_xact_lock({LIBRARY_PERSON_ASSIGN}, :k)')  # nosec B608


def _face_rows(rows: Iterable[Any]) -> list[FaceRow]:
    found = [
        FaceRow(
            r.face_key, to_wire(r.face_id), r.photo_key, r.det_score, r.side_px, r.video_frame_key
        )
        for r in rows
    ]
    return sorted(found, key=lambda f: f.face_key)


async def lock_person_assign(session: AsyncSession, lock_key: int, *, wait: bool) -> bool:
    """Hold the project's people lock to the end of the transaction; with ``wait`` false, ``False``
    when another transaction holds it."""
    if wait:
        await session.execute(_LOCK, {'k': lock_key})
        return True
    return bool((await session.execute(_TRY_LOCK, {'k': lock_key})).scalar_one())


async def project_faces(session: AsyncSession, project: uuid.UUID) -> list[FaceRow]:
    """Every face of the project, by key."""
    return _face_rows(await session.execute(_FACES, {'p': project}))


async def count_faces(session: AsyncSession, project: uuid.UUID, *, cap: int) -> int:
    """The number of the project's faces, or ``cap`` when it holds at least that many."""
    return int((await session.execute(_COUNT_FACES, {'p': project, 'cap': cap})).scalar_one())


@dataclass(frozen=True)
class FullRun:
    """The newest finished job of a kind: the highest face key it read (``0`` when it recorded none)
    and the grouping configuration digest it recorded (``None``: none)."""

    mark: int
    config: str | None


async def last_full_run(session: AsyncSession, project: uuid.UUID, kind: str) -> FullRun | None:
    """The newest finished job of ``kind``, ``None`` when no such job has finished."""
    row = (await session.execute(_LAST_FULL_RUN, {'p': project, 'kind': kind})).first()
    return None if row is None else FullRun(int(row.mark), row.config)


async def last_full_run_mark(session: AsyncSession, project: uuid.UUID, kind: str) -> int | None:
    """The highest face key the newest finished job of ``kind`` read, ``0`` for a run that recorded
    none, ``None`` when no such job has finished."""
    run = await last_full_run(session, project, kind)
    return None if run is None else run.mark


async def unheld_faces_since(
    session: AsyncSession, project: uuid.UUID, mark: int, *, cap: int
) -> int:
    """How many faces newer than ``mark`` no person holds (``assigned`` or ``confirmed``), up to
    ``cap``."""
    params = {'p': project, 'mark': mark, 'states': list(OWNING), 'cap': cap}
    return int((await session.execute(_UNHELD_SINCE, params)).scalar_one())


async def faces_of_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[FaceRow]:
    """The faces of the photos, by key."""
    if not photo_keys:
        return []
    rows = await session.execute(_FACES_OF_PHOTOS, {'p': project, 'photos': sorted(photo_keys)})
    return _face_rows(rows)


async def faces_by_key(
    session: AsyncSession, project: uuid.UUID, face_keys: Iterable[int]
) -> list[FaceRow]:
    """The faces that exist among ``face_keys``, by key."""
    wanted = sorted(set(face_keys))
    if not wanted:
        return []
    return _face_rows(await session.execute(_FACES_BY_KEY, {'p': project, 'faces': wanted}))


async def face_people(session: AsyncSession, project: uuid.UUID) -> list[FacePerson]:
    """Each face that has a person in ``face_state``, with its state."""
    rows = await session.execute(_FACE_PEOPLE, {'p': project})
    return [FacePerson(r.face_key, r.person_entity_key, r.person_state) for r in rows]


async def people_of_faces(
    session: AsyncSession, project: uuid.UUID, face_keys: Sequence[int]
) -> dict[int, tuple[int | None, str]]:
    """``(person key or None, person_state)`` of each face that has a ``face_state`` row."""
    if not face_keys:
        return {}
    rows = await session.execute(_PEOPLE_OF_FACES, {'p': project, 'faces': sorted(face_keys)})
    return {r.face_key: (r.person_entity_key, r.person_state) for r in rows}


async def persons(session: AsyncSession, project: uuid.UUID) -> list[PersonRow]:
    """Every person entity of the project: whether a person named or curated it, and its merge target."""
    rows = await session.execute(_PERSONS, {'p': project})
    return [PersonRow(r.entity_key, bool(r.named), r.merged_into, bool(r.curated)) for r in rows]


_FOLLOW = text(
    'UPDATE entities e SET successor_key = v.successor '
    'FROM unnest(CAST(:persons AS bigint[]), CAST(:successors AS bigint[])) AS v(person, successor) '
    'JOIN entities n ON n.entity_key = v.successor AND n.project_id = :p '
    'WHERE e.entity_key = v.person AND e.project_id = :p '
    'AND e.successor_key IS DISTINCT FROM v.successor'
)
_STANDS_AGAIN = text(
    'UPDATE entities SET successor_key = NULL WHERE entity_key = ANY(CAST(:persons AS bigint[])) '
    'AND project_id = :p AND successor_key IS NOT NULL'
)


async def store_successors(
    session: AsyncSession,
    project: uuid.UUID,
    successors: Mapping[int, int],
    standing: Collection[int],
) -> None:
    """Each person a grouping run left without faces names the one that took them (one that is gone by now is
    named by nobody); a person of ``standing`` holds faces and names none (the primary key of ``entities``)."""
    if standing:
        await session.execute(_STANDS_AGAIN, {'p': project, 'persons': sorted(standing)})
    if successors:
        await session.execute(
            _FOLLOW,
            {'p': project, 'persons': list(successors), 'successors': list(successors.values())},
        )


async def has_persons(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the project has at least one person (one that is not merged into another)."""
    return (await session.execute(_ANY_PERSON, {'p': project})).first() is not None


async def persons_under_forget(session: AsyncSession, project: uuid.UUID) -> set[int]:
    """The persons whose erasure is running: no face is added to them meanwhile."""
    return {r.entity_key for r in await session.execute(_UNDER_FORGET, {'p': project})}


async def persons_named_by_rules(session: AsyncSession, project: uuid.UUID) -> set[int]:
    """The persons an exclusion rule of the library names, by the key the rule stores."""
    return {int(r.entity_key) for r in await session.execute(_RULE_PERSONS, {'p': project})}


@dataclass(frozen=True)
class Prototype:
    """A reference face: the person its edge names, and the person and state ``face_state`` holds
    now (a person's reject or move since the run that chose it shows here first)."""

    face_key: int
    person_key: int
    state_person: int | None
    state: str


async def prototypes(session: AsyncSession, project: uuid.UUID) -> list[Prototype]:
    """Every reference face of the project with its face's current state."""
    rows = await session.execute(_PROTOTYPES, {'p': project})
    return [
        Prototype(r.subject_key, r.entity_key, r.person_entity_key, r.person_state) for r in rows
    ]


async def edge_persons(
    session: AsyncSession, project: uuid.UUID, face_keys: Sequence[int], names: Sequence[str]
) -> dict[int, set[int]]:
    """The persons the faces' edges of analysers ``names`` name, as stored (not chain ends)."""
    if not face_keys:
        return {}
    rows = await session.execute(
        _EDGES_OF_FACES, {'p': project, 'faces': sorted(face_keys), 'names': list(names)}
    )
    out: dict[int, set[int]] = {}
    for r in rows:
        out.setdefault(r.subject_key, set()).add(r.entity_key)
    return out


async def replace_face_edges(
    session: AsyncSession,
    project: uuid.UUID,
    face_keys: Sequence[int],
    names: Sequence[str],
    edges: Sequence[EdgeWrite],
) -> int:
    """Make the edges of analysers named ``names`` on ``face_keys`` exactly ``edges``: the others
    are deleted (any version), these inserted or their weight updated when it differs. The caller
    holds the people lock and the faces. The rows changed."""
    if not face_keys:
        return 0
    deleted = await session.execute(
        _DELETE_EDGES,
        {
            'p': project,
            'faces': sorted(face_keys),
            'names': list(names),
            'keep_face': [e.face_key for e in edges],
            'keep_person': [e.person_key for e in edges],
            'keep_analyser': [e.analyser_id for e in edges],
        },
    )
    rows = [
        {
            'entity_key': e.person_key,
            'project_id': project,
            'subject_kind': FACE,
            'subject_key': e.face_key,
            'analyser_id': e.analyser_id,
            'weight': e.weight,
        }
        for e in edges
    ]
    written = await upsert_distinct(
        session,
        EntityEdge,
        rows,
        key=('entity_key', 'subject_kind', 'subject_key', 'analyser_id'),
        no_compare=('project_id',),
    )
    return rows_affected(deleted) + written


async def pending_photos(
    session: AsyncSession, project: uuid.UUID, *, after: int, limit: int
) -> list[int]:
    """The next photos, by key after ``after``, whose ``face_grouping`` row is ``pending``."""
    rows = await session.execute(_PENDING, {'p': project, 'after': after, 'n': limit})
    return [r.photo_key for r in rows]


async def open_grouping_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """Those of the photos whose ``face_grouping`` row is not ``done``."""
    if not photo_keys:
        return []
    rows = await session.execute(_OPEN_OF_PHOTOS, {'p': project, 'photos': sorted(photo_keys)})
    return sorted(r.photo_key for r in rows)


async def person_face_rows(
    session: AsyncSession, project: uuid.UUID, person_keys: Sequence[int]
) -> list[tuple[int, int]]:
    """``(face_key, photo_key)`` of the faces assigned to or confirmed in the persons."""
    if not person_keys:
        return []
    rows = await session.execute(
        _PERSON_FACES, {'p': project, 'persons': sorted(person_keys), 'states': list(OWNING)}
    )
    return [(r.face_key, r.photo_key) for r in rows]
