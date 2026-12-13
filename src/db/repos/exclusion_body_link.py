"""The SQL of the body link of a person rule: the person-class boxes that hold a face of the person
(the anchors), the filter a same-event target must pass, the candidate rows the link writes and the
face-labelled boxes of the events the cut is fitted from.

Every function takes a session inside ``project_tx`` and never commits; every read is by set and names
its index (the plans are checked by ``tests/db/test_body_link_plans.py``). The nearest-box search itself
is :func:`src.services.vector_index.search.search_space` over the item (crop) space, with
:func:`target_filter` as its filter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.db.queries.item_filter import FilterSql
from src.db.repos.exclusion_sweep import COVERING, OWNING
from src.domain.exclusion_body_link import PERSON_CLASS


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())

# The centre of face ``{f}`` lies inside box ``{b}`` (both are fractions of the frame).
_INSIDE: Final = (
    '(({f}.bbox[1] + {f}.bbox[3]) / 2) BETWEEN {b}.bbox[1] AND {b}.bbox[3] '
    'AND (({f}.bbox[2] + {f}.bbox[4]) / 2) BETWEEN {b}.bbox[2] AND {b}.bbox[4]'
)
_SOME_FACE_INSIDE: Final = (
    'EXISTS (SELECT 1 FROM faces xf WHERE xf.photo_key = s.photo_key AND '  # nosec B608  constant fragments
    + _INSIDE.format(f='xf', b='s')
    + ')'
)
_ONLY_FACE: Final = (
    'NOT EXISTS (SELECT 1 FROM faces o WHERE o.photo_key = s.photo_key AND o.face_key <> f.face_key '  # nosec B608  constant fragments
    'AND ' + _INSIDE.format(f='o', b='s') + ')'
)
# The box's class: the project's name for it, else the detector's (class identity is the name).
_CLASS: Final = (
    'lower(COALESCE((SELECT pc.name FROM project_classes pc WHERE pc.project_id = s.project_id '
    'AND pc.class_id = s.class_id), s.detector_class_name))'
)
_PERSON_FACE_IN_PHOTO: Final = (
    'EXISTS (SELECT 1 FROM faces pf JOIN face_state pfs ON pfs.face_key = pf.face_key '
    'WHERE pf.photo_key = {photo} AND pfs.person_entity_key = {person} '
    'AND pfs.person_state = ANY(CAST({states} AS text[])))'
)
_DECIDED: Final = (
    'EXISTS (SELECT 1 FROM photo_exclusions d WHERE d.photo_key = {photo} AND d.rule_key = {rule})'
)

# The person's own person-class boxes with the event each stands in, at most :per_event per event (best
# detected face first): the person's faces read ``ix_face_state_person_entity_key``, their photo's boxes
# ``ix_item_state_photo_rank`` and the event the photo is in ``ix_membership_state_subject``. A box that
# holds a second face is no anchor (its crop would mix two people).
_ANCHORS = text(
    'SELECT event, item_key, photo_key FROM (SELECT m.entity_key AS event, s.item_key, s.photo_key, '  # nosec B608  constant fragments
    'row_number() OVER (PARTITION BY m.entity_key ORDER BY f.det_score DESC NULLS LAST, s.item_key) AS n '
    'FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'JOIN item_state s ON s.photo_key = f.photo_key '
    "JOIN membership_state m ON m.project_id = :p AND m.subject_kind = 'photo' "
    'AND m.subject_key = s.photo_key '
    "JOIN entities e ON e.entity_key = m.entity_key AND e.kind = 'event' "
    'WHERE fs.project_id = :p AND fs.person_entity_key = :person AND fs.person_state = ANY(:states) '
    f'AND {_CLASS} = :klass AND NOT s.excluded AND '
    + _INSIDE.format(f='f', b='s')
    + f' AND {_ONLY_FACE}) r WHERE n <= :per_event ORDER BY event, n LIMIT :limit'
).bindparams(bindparam('states', type_=ARRAY(Text())))

# The target filter of one anchor's search (alias ``s`` is ``item_state``): a person-class box of the
# anchor's event (the primary key of ``membership_state``) with no face in it, in a photo that is not
# in the trash, that the person's own face does not cover and that nobody has decided for the rule
# (the primary key of ``photo_exclusions``): a photo a person released is never proposed again.
TARGET_WHERE: Final = (
    "EXISTS (SELECT 1 FROM membership_state xm WHERE xm.entity_key = :xb_event AND xm.subject_kind = 'photo' "  # nosec B608  constant fragments
    'AND xm.subject_key = s.photo_key) '
    f'AND {_CLASS} = :xb_class AND NOT s.excluded '
    f'AND NOT {_SOME_FACE_INSIDE} '
    'AND NOT EXISTS (SELECT 1 FROM photo_state xp WHERE xp.photo_key = s.photo_key '
    'AND xp.trashed_at IS NOT NULL) '
    'AND NOT '
    + _PERSON_FACE_IN_PHOTO.format(photo='s.photo_key', person=':xb_person', states=':xb_states')
    + ' AND NOT '
    + _DECIDED.format(photo='s.photo_key', rule=':xb_rule')
)

# The photos of some boxes (the primary key of ``item_state``).
_PHOTOS_OF_ITEMS = text(
    'SELECT item_key, photo_key FROM item_state WHERE project_id = :p AND item_key = ANY(:items)'
).bindparams(bindparam('items', type_=_KEYS))

# The candidates of a link, one row per photo (``face_key`` empty): none for a photo the person's own
# face covers or one decided for the rule; a repeat with the same score writes nothing (the unique
# index of ``exclusion_candidates``, which leads with ``rule_key``).
# upsert kept as written: already guarded by IS DISTINCT FROM; it is INSERT ... SELECT over arrays with RETURNING, not a row mapping
_UPSERT = text(
    'INSERT INTO exclusion_candidates (project_id, rule_key, photo_key, face_key, evidence, score) '  # nosec B608  constant fragments
    "SELECT :p, :rule, u.photo_key, CAST(NULL AS bigint), 'body', u.score FROM unnest("
    'CAST(:photos AS bigint[]), CAST(:scores AS real[])) AS u(photo_key, score) WHERE NOT '
    + _PERSON_FACE_IN_PHOTO.format(photo='u.photo_key', person=':person', states=':states')
    + ' AND NOT '  # nosec B608  constant fragments
    + _DECIDED.format(photo='u.photo_key', rule=':rule')
    + ' ON CONFLICT (rule_key, photo_key, evidence, face_key) DO UPDATE SET score = EXCLUDED.score '  # nosec B608  constant fragments
    'WHERE exclusion_candidates.score IS DISTINCT FROM EXCLUDED.score RETURNING candidate_key'
).bindparams(bindparam('states', type_=ARRAY(Text())))

# The face-labelled person boxes of the next :events events after :after (the entity key), for the
# cut's fit: one row per box that holds exactly one face with a person, and a last row with no box that
# names the page's last event (the primary key of ``entities`` pages the events; the event's photos are
# its ``membership_state`` primary key), so a page of events with no labelled box still advances.
_LABELLED = text(
    'WITH ev AS (SELECT entity_key FROM entities WHERE project_id = :p '  # nosec B608  constant fragments
    "AND kind = 'event' AND entity_key > :after ORDER BY entity_key LIMIT :events) "
    'SELECT m.entity_key AS event, s.item_key, fs.person_entity_key AS person FROM ev '
    "JOIN membership_state m ON m.entity_key = ev.entity_key AND m.subject_kind = 'photo' "
    'JOIN item_state s ON s.photo_key = m.subject_key '
    'JOIN faces f ON f.photo_key = s.photo_key JOIN face_state fs ON fs.face_key = f.face_key '
    f'WHERE fs.person_state = ANY(:states) AND {_CLASS} = :klass AND NOT s.excluded AND '
    + _INSIDE.format(f='f', b='s')
    + f' AND {_ONLY_FACE} '  # nosec B608  constant fragments
    'UNION ALL SELECT max(entity_key), NULL, NULL FROM ev ORDER BY event, item_key'
).bindparams(bindparam('states', type_=ARRAY(Text())))


async def anchor_boxes(
    session: AsyncSession, project: uuid.UUID, person: int, *, per_event: int, limit: int
) -> list[tuple[int, int, int]]:
    """``(event_key, item_key, photo_key)`` of the person's own person-class boxes, events in key order."""
    found = await session.execute(
        _ANCHORS,
        {
            'p': project,
            'person': person,
            'states': list(OWNING),
            'klass': PERSON_CLASS,
            'per_event': per_event,
            'limit': limit,
        },
    )
    return [(int(r.event), int(r.item_key), int(r.photo_key)) for r in found]


def target_filter(event: int, rule: int, person: int) -> FilterSql:
    """The filter of the search for the bodies of ``person`` in ``event`` (see :data:`TARGET_WHERE`)."""
    return FilterSql(
        TARGET_WHERE,
        {
            'xb_event': event,
            'xb_rule': rule,
            'xb_person': person,
            'xb_class': PERSON_CLASS,
            'xb_states': list(COVERING),
        },
    )


async def photos_of_items(
    session: AsyncSession, project: uuid.UUID, items: Sequence[int]
) -> dict[int, int]:
    """The photo of each box among ``items`` that exists."""
    if not items:
        return {}
    found = await session.execute(_PHOTOS_OF_ITEMS, {'p': project, 'items': sorted(set(items))})
    return {int(r.item_key): int(r.photo_key) for r in found}


async def write_candidates(
    session: AsyncSession,
    project: uuid.UUID,
    rule_key: int,
    person: int,
    rows: Sequence[tuple[int, float]],
) -> int:
    """Insert or re-score ``(photo_key, score)`` body candidates of the rule; how many rows changed."""
    if not rows:
        return 0
    photos, scores = (list(c) for c in zip(*rows, strict=True))
    found = await session.execute(
        _UPSERT,
        {
            'p': project,
            'rule': rule_key,
            'person': person,
            'photos': photos,
            'scores': scores,
            'states': list(COVERING),
        },
    )
    return len(found.all())


async def labelled_boxes(
    session: AsyncSession, project: uuid.UUID, *, after: int, events: int
) -> tuple[list[tuple[int, int, int]], int | None]:
    """``(event_key, item_key, person_key)`` of the boxes in the next ``events`` events after ``after``
    that hold exactly one face with a person (assigned or confirmed), in event order, and the last event
    of the page (``None`` when no event is left)."""
    found = await session.execute(
        _LABELLED,
        {
            'p': project,
            'after': after,
            'events': events,
            'states': list(OWNING),
            'klass': PERSON_CLASS,
        },
    )
    rows = found.all()
    boxes = [(int(r.event), int(r.item_key), int(r.person)) for r in rows if r.item_key is not None]
    last = [int(r.event) for r in rows if r.item_key is None and r.event is not None]
    return boxes, (last[0] if last else None)


__all__ = [
    'TARGET_WHERE',
    'anchor_boxes',
    'labelled_boxes',
    'photos_of_items',
    'target_filter',
    'write_candidates',
]
