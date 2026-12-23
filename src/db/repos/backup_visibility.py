"""The statements that keep a share that stays live from showing more after a restore or its undo.

The two superuser sessions of ``backup_shares``; ``src/services/backup/restore_visibility.py`` holds the rules. A
photo is the same photo on both sides when its library and image id are, a rule when its library and rule id are,
a person or album when its library and entity id are. Reads are keyset pages or one set read per page, writes are
batched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from sqlalchemy import BigInteger, and_, bindparam, delete, insert, select, text, update
from sqlalchemy.dialects.postgresql import ARRAY, insert as pg_insert

from src.db.models.claims import Claim
from src.db.models.config import ProjectSettings
from src.db.models.gallery import Entity, EntityState, FaceState, MembershipState, PhotoState
from src.db.models.items import Face
from src.db.models.library_advanced import (
    ExclusionCandidate,
    ExclusionRule,
    PhotoExclusion,
    PrivacyPolicy,
)
from src.db.models.phone import MARK_PHOTO, PhoneSyncMark
from src.db.models.photos import Photo
from src.db.models.sharing import AlbumShare
from src.db.repos.backup_shares import keyset_pages
from src.db.repos.photo_refresh import CLEAR_PLACES_SQL
from src.domain.fold_face import ASSIGNED, CONFIRMED, SUGGESTED


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from sqlalchemy import Select, Table
    from sqlalchemy.orm import Session

_PHOTOS: Final = cast('Table', Photo.__table__)
_STATE: Final = cast('Table', PhotoState.__table__)
_CLAIMS: Final = cast('Table', Claim.__table__)
_PRIVACY: Final = cast('Table', PrivacyPolicy.__table__)
_SETTINGS: Final = cast('Table', ProjectSettings.__table__)
_RULES: Final = cast('Table', ExclusionRule.__table__)
_DECISIONS: Final = cast('Table', PhotoExclusion.__table__)
_CANDIDATES: Final = cast('Table', ExclusionCandidate.__table__)
_ENTITIES: Final = cast('Table', Entity.__table__)
_ENTITY_STATE: Final = cast('Table', EntityState.__table__)
_MEMBERS: Final = cast('Table', MembershipState.__table__)
_ALBUMS: Final = cast('Table', AlbumShare.__table__)
_FACES: Final = cast('Table', Face.__table__)
_FACE_STATE: Final = cast('Table', FaceState.__table__)
_MARKS: Final = cast('Table', PhoneSyncMark.__table__)

CARRIED: Final = (
    'hidden',
    'archived',
    'trashed_at',
    'locked',
    'locked_at',
    'lat',
    'lon',
    'location_source',
)
"""The columns of ``photo_state`` that decide whether a list or a share shows a photo, and where it says it was
taken."""
_REOPEN_PLACES_SQL: Final = text(
    "UPDATE analysis_ledger SET state = 'pending', updated_at = now() "
    "WHERE photo_key = ANY(:keys) AND kind = 'geocoder'"
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
"""The place job's row of each photo, open again (the primary key of ``analysis_ledger``)."""
_RULE_UPDATES: Final = (
    'subject_kind',
    'subject',
    'level',
    'enabled',
    'note',
    'revision',
    'updated_at',
)


def _rows(session: Session, statement: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in session.execute(statement).mappings()]


def _many(session: Session, statement: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    if rows:
        session.execute(statement, [dict(r) for r in rows])


def project_ids(session: Session) -> set[uuid.UUID]:
    return set(session.execute(text('SELECT id FROM projects')).scalars())


# --- photos and their marks ---------------------------------------------------------------------------------


def _photo_states() -> Select[Any]:
    return select(
        _PHOTOS.c.project_id,
        _PHOTOS.c.image_id,
        _STATE.c.photo_key,
        _STATE.c.taken_local,
        *(_STATE.c[name] for name in CARRIED),
    ).select_from(_STATE.join(_PHOTOS, _PHOTOS.c.photo_key == _STATE.c.photo_key))


def photo_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    return keyset_pages(session, _photo_states(), _STATE.c.photo_key)


def photos_named(
    session: Session, projects: Collection[uuid.UUID], image_ids: Collection[uuid.UUID]
) -> list[dict[str, Any]]:
    """The photos of these names (``uq_photos_image_id``)."""
    if not image_ids:
        return []
    statement = _photo_states().where(
        _PHOTOS.c.project_id.in_(list(projects)), _PHOTOS.c.image_id.in_(list(image_ids))
    )
    return _rows(session, statement)


def last_photo_key(session: Session) -> int:
    """The highest photo key the database has given out: every photo added from now on has a higher one."""
    found = session.execute(
        text(
            "SELECT pg_sequence_last_value(pg_get_serial_sequence('photos', 'photo_key')::regclass)"
        )
    )
    return found.scalar() or 0


def erased_photo_pages(
    session: Session, project: uuid.UUID, above: int
) -> Iterator[list[dict[str, Any]]]:
    """The photos with a key above ``above`` that the library held and holds no more: the mark their delete left
    for the phones (``pk_phone_sync_marks``). ``op.periodic.phone_sync_prune`` keeps these marks for as long as a
    restore can be undone."""
    statement = select(_MARKS.c.key1, _MARKS.c.wire1).where(
        _MARKS.c.project_id == project,
        _MARKS.c.kind == MARK_PHOTO,
        _MARKS.c.key1 > above,
        _MARKS.c.deleted,
    )
    return keyset_pages(session, statement, _MARKS.c.key1)


def set_state(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_key`` and :data:`CARRIED`."""
    statement = update(_STATE).where(_STATE.c.photo_key == bindparam('b_key'))
    _many(session, statement, rows)


def forget_places(session: Session, photo_keys: Sequence[int]) -> None:
    """The place words of moved photos go (they named where the photo was), and the place job computes them
    again."""
    if not photo_keys:
        return
    for statement in (CLEAR_PLACES_SQL, _REOPEN_PLACES_SQL):
        session.execute(statement, {'keys': list(photo_keys)})


_UNWITHDRAWN: Final = text(
    """SELECT c.claim_id, c.project_id, c.photo_key, c.payload FROM claims c
WHERE c.photo_key = ANY(:keys) AND c.kind = :kind
  AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)
ORDER BY c.claim_id"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


def unwithdrawn_claims(
    session: Session, photo_keys: Sequence[int], kind: str
) -> list[dict[str, Any]]:
    """The claims of one kind on these photos that still count (``ix_claims_photo``), oldest first."""
    if not photo_keys:
        return []
    statement = _UNWITHDRAWN.bindparams(keys=list(photo_keys), kind=kind)
    return _rows(session, statement)


def append_claims(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """The claims that make the rows written here, so a later fold of the photo or album keeps them."""
    _many(session, insert(_CLAIMS), rows)


# --- the settings that say how much a share shows -----------------------------------------------------------


def policy_rows(session: Session) -> list[dict[str, Any]]:
    return _rows(session, select(_PRIVACY))


def put_policies(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    statement = pg_insert(_PRIVACY)
    _many(
        session,
        statement.on_conflict_do_update(
            index_elements=['project_id'],
            set_={c.name: statement.excluded[c.name] for c in _PRIVACY.c if c.name != 'project_id'},
        ),
        rows,
    )


def location_rows(session: Session) -> list[dict[str, Any]]:
    return _rows(session, select(_SETTINGS.c.project_id, _SETTINGS.c.location_policy))


def put_locations(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``project_id``, ``location_policy`` and ``updated_by`` (for a row made here)."""
    statement = pg_insert(_SETTINGS)
    _many(
        session,
        statement.on_conflict_do_update(
            index_elements=['project_id'],
            set_={'location_policy': statement.excluded.location_policy},
            where=_SETTINGS.c.location_policy != statement.excluded.location_policy,
        ),
        rows,
    )


# --- keep-out rules, their decisions and candidates ---------------------------------------------------------


def rule_rows(session: Session) -> list[dict[str, Any]]:
    """Every keep-out rule (at most 200 a library), with the public id of the person or album it names."""
    named = _RULES.c.subject['entity_key'].astext.cast(BigInteger)
    statement = select(_RULES, _ENTITIES.c.entity_id.label('entity_id')).select_from(
        _RULES.outerjoin(
            _ENTITIES,
            and_(_ENTITIES.c.entity_key == named, _ENTITIES.c.project_id == _RULES.c.project_id),
        )
    )
    return _rows(session, statement)


def entity_keys(
    session: Session, projects: Collection[uuid.UUID], entity_ids: Collection[uuid.UUID]
) -> dict[tuple[uuid.UUID, uuid.UUID], int]:
    """The keys of these entities (``uq_entities_entity_id``), by library and public id."""
    if not entity_ids:
        return {}
    statement = select(_ENTITIES.c.project_id, _ENTITIES.c.entity_id, _ENTITIES.c.entity_key).where(
        _ENTITIES.c.project_id.in_(list(projects)), _ENTITIES.c.entity_id.in_(list(entity_ids))
    )
    return {(r.project_id, r.entity_id): r.entity_key for r in session.execute(statement)}


def put_rules(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Make each rule, or write it over the one of the same library and rule id."""
    statement = pg_insert(_RULES)
    _many(
        session,
        statement.on_conflict_do_update(
            index_elements=['project_id', 'rule_id'],
            set_={name: statement.excluded[name] for name in _RULE_UPDATES},
        ),
        rows,
    )


def rule_keys(session: Session) -> dict[tuple[uuid.UUID, uuid.UUID], int]:
    statement = select(_RULES.c.project_id, _RULES.c.rule_id, _RULES.c.rule_key)
    return {(r.project_id, r.rule_id): r.rule_key for r in session.execute(statement)}


def merged_persons(session: Session) -> dict[int, int]:
    """Each merged person's key and the key it was merged into."""
    statement = select(_ENTITY_STATE.c.entity_key, _ENTITY_STATE.c.merged_into).where(
        _ENTITY_STATE.c.kind == 'person', _ENTITY_STATE.c.merged_into.is_not(None)
    )
    return {r.entity_key: r.merged_into for r in session.execute(statement)}


def album_photo_pages(
    session: Session, project: uuid.UUID, album_id: uuid.UUID
) -> Iterator[list[dict[str, Any]]]:
    """The photos of one album (``uq_entities_entity_id``, then the members' primary key)."""
    statement = select(_PHOTOS.c.image_id, _MEMBERS.c.subject_key).select_from(
        _ENTITIES.join(_MEMBERS, _MEMBERS.c.entity_key == _ENTITIES.c.entity_key).join(
            _PHOTOS, _PHOTOS.c.photo_key == _MEMBERS.c.subject_key
        )
    )
    statement = statement.where(
        _ENTITIES.c.project_id == project,
        _ENTITIES.c.entity_id == album_id,
        _MEMBERS.c.subject_kind == 'photo',
    )
    return keyset_pages(session, statement, _MEMBERS.c.subject_key)


def person_photo_pages(session: Session, person_key: int) -> Iterator[list[dict[str, Any]]]:
    """The photos holding a face of the person, assigned, confirmed or in the question band."""
    statement = select(_FACE_STATE.c.face_key, _PHOTOS.c.image_id).select_from(
        _FACE_STATE.join(_FACES, _FACES.c.face_key == _FACE_STATE.c.face_key).join(
            _PHOTOS, _PHOTOS.c.photo_key == _FACES.c.photo_key
        )
    )
    statement = statement.where(
        _FACE_STATE.c.person_entity_key == person_key,
        _FACE_STATE.c.person_state.in_((ASSIGNED, CONFIRMED, SUGGESTED)),
    )
    return keyset_pages(session, statement, _FACE_STATE.c.face_key)


def _under_rules(table: Table) -> Any:
    """``table`` (rows of a photo under a rule) with the names both sides share."""
    return table.join(_PHOTOS, _PHOTOS.c.photo_key == table.c.photo_key).join(
        _RULES, _RULES.c.rule_key == table.c.rule_key
    )


def decision_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    statement = select(
        _DECISIONS.c.photo_key,
        _DECISIONS.c.rule_key,
        _DECISIONS.c.decision,
        _PHOTOS.c.project_id,
        _PHOTOS.c.image_id,
        _RULES.c.rule_id,
    ).select_from(_under_rules(_DECISIONS))
    return keyset_pages(session, statement, _DECISIONS.c.photo_key, _DECISIONS.c.rule_key)


def decisions_of(session: Session, photo_keys: Collection[int]) -> dict[tuple[int, int], str]:
    """The decisions on these photos (``pk_photo_exclusions``)."""
    if not photo_keys:
        return {}
    statement = select(_DECISIONS.c.photo_key, _DECISIONS.c.rule_key, _DECISIONS.c.decision).where(
        _DECISIONS.c.photo_key.in_(list(photo_keys))
    )
    return {(r.photo_key, r.rule_key): r.decision for r in session.execute(statement)}


def drop_releases(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_photo`` and ``b_rule``; only a ``released`` decision goes."""
    statement = delete(_DECISIONS).where(
        _DECISIONS.c.photo_key == bindparam('b_photo'),
        _DECISIONS.c.rule_key == bindparam('b_rule'),
        _DECISIONS.c.decision == 'released',
    )
    _many(session, statement, rows)


def put_decisions(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    statement = pg_insert(_DECISIONS)
    _many(
        session,
        statement.on_conflict_do_update(
            index_elements=['photo_key', 'rule_key'],
            set_={'decision': statement.excluded.decision},
        ),
        rows,
    )


def candidate_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    statement = select(
        _CANDIDATES.c.candidate_key,
        _CANDIDATES.c.evidence,
        _CANDIDATES.c.score,
        _PHOTOS.c.project_id,
        _PHOTOS.c.image_id,
        _RULES.c.rule_id,
    ).select_from(_under_rules(_CANDIDATES))
    return keyset_pages(session, statement, _CANDIDATES.c.candidate_key)


def candidates_held(
    session: Session, rules: Collection[int], photo_keys: Collection[int]
) -> set[tuple[int, int]]:
    """Which of these rules already hold which of these photos as candidates."""
    if not rules or not photo_keys:
        return set()
    statement = select(_CANDIDATES.c.rule_key, _CANDIDATES.c.photo_key).where(
        _CANDIDATES.c.rule_key.in_(list(rules)), _CANDIDATES.c.photo_key.in_(list(photo_keys))
    )
    return {(r.rule_key, r.photo_key) for r in session.execute(statement)}


def add_candidates(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    _many(session, pg_insert(_CANDIDATES).on_conflict_do_nothing(), rows)


# --- the photos of a shared album ---------------------------------------------------------------------------


def _shared_albums(session: Session) -> list[int]:
    statement = select(_ALBUMS.c.album_entity_key).distinct().order_by(_ALBUMS.c.album_entity_key)
    return list(session.execute(statement).scalars())


def shared_member_pages(session: Session) -> Iterator[list[dict[str, Any]]]:
    """The photos of every album that has a share, album by album: a page of one album starts at its own place in
    the members' primary key ``(entity_key, subject_kind, subject_key)``. Paging over all the albums at once by
    ``(entity_key, subject_key)`` would read the album again from its start for every page."""
    statement = select(
        _MEMBERS.c.entity_key,
        _MEMBERS.c.subject_key,
        _MEMBERS.c.subject_key.label('photo_key'),
        _PHOTOS.c.project_id,
        _PHOTOS.c.image_id,
        _ENTITIES.c.entity_id.label('album_id'),
    ).select_from(
        _MEMBERS.join(_ENTITIES, _ENTITIES.c.entity_key == _MEMBERS.c.entity_key).join(
            _PHOTOS, _PHOTOS.c.photo_key == _MEMBERS.c.subject_key
        )
    )
    for album in _shared_albums(session):
        of_album = statement.where(
            _MEMBERS.c.entity_key == album, _MEMBERS.c.subject_kind == 'photo'
        )
        yield from keyset_pages(session, of_album, _MEMBERS.c.subject_key)


def members_held(
    session: Session,
    projects: Collection[uuid.UUID],
    album_ids: Collection[uuid.UUID],
    image_ids: Collection[uuid.UUID],
) -> set[tuple[uuid.UUID, uuid.UUID]]:
    """Which of these photos are in which of these albums, as ``(album id, image id)``. The albums and the photos
    are named first, so the members are read by their whole primary key and never as whole albums."""
    if not album_ids or not image_ids:
        return set()
    named = select(_PHOTOS.c.photo_key, _PHOTOS.c.image_id).where(
        _PHOTOS.c.project_id.in_(list(projects)), _PHOTOS.c.image_id.in_(list(image_ids))
    )
    photos = {r.photo_key: r.image_id for r in session.execute(named)}
    albums = {key: album for (_p, album), key in entity_keys(session, projects, album_ids).items()}
    return {
        (albums[album], photos[photo])
        for album, photo in _memberships(session, list(albums), list(photos))
    }


_MEMBERSHIPS: Final = text(
    """SELECT a.k AS album, p.k AS photo
FROM unnest(:albums) AS a(k) CROSS JOIN unnest(:photos) AS p(k)
CROSS JOIN LATERAL (SELECT 1 AS held FROM membership_state m
                    WHERE m.entity_key = a.k AND m.subject_kind = 'photo' AND m.subject_key = p.k LIMIT 1) x"""
).bindparams(
    bindparam('albums', type_=ARRAY(BigInteger())), bindparam('photos', type_=ARRAY(BigInteger()))
)
"""One probe of ``pk_membership_state`` a photo: the LIMIT keeps it one (PostgreSQL 18, 7.2.1.5 "LATERAL
Subqueries"). As a plain join the planner reads a large album whole through ``ix_membership_state_weight``."""


def _memberships(
    session: Session, albums: Sequence[int], photos: Sequence[int]
) -> list[tuple[int, int]]:
    """The ``(album key, photo key)`` pairs that are members."""
    if not albums or not photos:
        return []
    found = session.execute(_MEMBERSHIPS, {'albums': albums, 'photos': photos})
    return [(r.album, r.photo) for r in found]


def remove_members(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    """Each row holds ``b_entity`` and ``b_photo``; the album's count moves with it."""
    if not rows:
        return
    statement = delete(_MEMBERS).where(
        _MEMBERS.c.entity_key == bindparam('b_entity'),
        _MEMBERS.c.subject_kind == 'photo',
        _MEMBERS.c.subject_key == bindparam('b_photo'),
    )
    _many(session, statement, rows)
    lost = (
        update(_ENTITY_STATE)
        .where(_ENTITY_STATE.c.entity_key == bindparam('b_entity'))
        .values(member_count=_ENTITY_STATE.c.member_count - 1)
    )
    _many(session, lost, [{'b_entity': r['b_entity']} for r in rows])
