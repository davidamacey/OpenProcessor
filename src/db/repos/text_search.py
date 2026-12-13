"""Writers of the text-search copies and of the item-crop OCR lines (15b section 8).

Fragment and word search read owner-read copies (``txt.item_box_text``, ``txt.item_line_text``)
through security-definer functions, because row security keeps ``LIKE`` off an index on the
tables themselves. The copies are written only through ``txt.put_box_text`` and
``txt.put_line_text``, which take rows of the bound project only; each call here passes arrays
ordered by ``item_key``. Every function takes a session already inside ``project_tx`` and never
commits; the caller holds the ``items`` locks of the keys it passes (lock rank 6, 15a section 7),
so two writers of one item serialise before they read what they copy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, delete, insert, select, text

from src.db.models.boxes import TextLine
from src.db.models.items import Item
from src.db.repos.upserts import any_of
from src.domain.item_text import item_text_tokens


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PUT_CHUNK: Final = 10000
"""The most keys one ``txt.put_*`` call accepts (``txt_search.sql``)."""

LINE_INSERT_CHUNK: Final = 1000
"""The most ``text_lines`` rows one INSERT carries: 1,000 rows of 11 columns stay far under the
65,535 bind parameters of the wire protocol."""

# The copy holds look-alike keys, not strict folds (plan 15 section 4.6): a fragment, a word or a near search of it
# compares keys, and the strict fold stays on ``box_state`` for the entries.
_PUT_BOX_TEXT = text(
    'SELECT txt.put_box_text(s.keys, s.folds) FROM ('
    'SELECT array_agg(c.k ORDER BY c.k) AS keys, array_agg(x.folds ORDER BY c.k) AS folds '
    'FROM unnest(:changed) AS c(k) LEFT JOIN LATERAL ('
    "SELECT string_agg(txt.lookalike_key(b.text_fold), ' ' ORDER BY b.box_id) AS folds FROM box_state b "
    'WHERE b.item_key = c.k AND b.text_fold IS NOT NULL) x ON true) s'
).bindparams(bindparam('changed', type_=ARRAY(BigInteger())))

_PUT_LINE_TEXT = text('SELECT txt.put_line_text(:keys, :words)').bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('words', type_=ARRAY(Text())),
)

_BOX_TEXT_COUNT = text('SELECT txt.box_text_count(:keys, :cap)').bindparams(
    bindparam('keys', type_=ARRAY(BigInteger()))
)

COUNT_CAP: Final = 100_000
"""The most rows :func:`count_box_text` counts (the function's own bound)."""


FUZZY_CANDIDATES_MAX: Final = 10001
"""The list cap plus one: this many candidates mark the total unknown (15b section 8, step 4)."""

_FUZZY_CANDIDATE_FOLDS = text(
    'WITH tk AS MATERIALIZED (SELECT k.item_key FROM txt.fuzzy_items(:key, CAST(:threshold AS real), :cap) '
    'AS k(item_key)) '
    'SELECT (SELECT count(*) FROM tk) AS n, ARRAY(SELECT DISTINCT b.text_fold FROM box_state b '
    'WHERE b.project_id = :project AND b.item_key IN (SELECT item_key FROM tk) '
    'AND b.text_fold IS NOT NULL) AS folds'
)


async def fuzzy_candidate_folds(
    session: AsyncSession, project_id: uuid.UUID, key: str, threshold: float
) -> tuple[list[str], bool]:
    """Step 4 of 15b section 8: the stored folds of the items whose fragment copy holds a word
    with ``key <% word`` at ``threshold`` (X7 through ``txt.fuzzy_items``), read from
    ``box_state`` under its policy by ``uq_box_state_item_box``; and whether the candidates reached
    :data:`FUZZY_CANDIDATES_MAX`. The caller keeps the folds within distance 1."""
    row = (
        await session.execute(
            _FUZZY_CANDIDATE_FOLDS,
            {
                'key': key,
                'threshold': threshold,
                'cap': FUZZY_CANDIDATES_MAX,
                'project': project_id,
            },
        )
    ).one()
    return list(row.folds), int(row.n) >= FUZZY_CANDIDATES_MAX


_NEAR_FOLDS = text('SELECT n.tok FROM txt.near_folds(:key, :edits, :cap) AS n(tok)')


async def near_folds(session: AsyncSession, key: str, max_edits: int) -> tuple[list[str], bool]:
    """The stored fold tokens within ``max_edits`` edits of ``key`` (Levenshtein, a swap counts two),
    found by the deletion keys of ``txt.near_folds`` (``ix_item_box_text_del_keys``), and whether they
    reached :data:`FUZZY_CANDIDATES_MAX`, so a total over them would undercount."""
    rows = await session.execute(
        _NEAR_FOLDS, {'key': key, 'edits': max_edits, 'cap': FUZZY_CANDIDATES_MAX}
    )
    folds = [str(r.tok) for r in rows]
    return folds, len(folds) >= FUZZY_CANDIDATES_MAX


_FOLDS_BY_KEY = text(
    'SELECT f.fold FROM public.op_plate_folds_by_key(:keys, :cap) AS f(fold)'
).bindparams(bindparam('keys', type_=ARRAY(Text())))


async def folds_by_key(session: AsyncSession, keys: Sequence[str]) -> tuple[list[str], bool]:
    """The stored folds of the live plate boxes whose look-alike key is one of ``keys`` (``op_plate_folds_by_key``,
    which reads ``ix_box_state_text_key`` past the row policy for the bound project), and whether they reached
    :data:`FUZZY_CANDIDATES_MAX`, so a total over them would undercount. Two folds with one key are both returned:
    a key finds entries, it never merges them."""
    if not keys:
        return [], False
    rows = await session.execute(_FOLDS_BY_KEY, {'keys': list(keys), 'cap': FUZZY_CANDIDATES_MAX})
    folds = sorted(str(r.fold) for r in rows)
    return folds, len(folds) >= FUZZY_CANDIDATES_MAX


_VIDEO_NEAR_KEYS = text(
    'SELECT n.k FROM public.op_video_plate_near_keys(:key, :edits, :cap) AS n(k)'
)
_VIDEO_FRAGMENT_KEYS = text(
    'SELECT n.k FROM public.op_video_plate_fragment_keys(:frag, :cap) AS n(k)'
)


async def video_near_keys(
    session: AsyncSession, key: str, max_edits: int
) -> tuple[list[str], bool]:
    """The look-alike keys of the plate readings of videos within ``max_edits`` edits of ``key``
    (``op_video_plate_near_keys``: the deletion keys of ``ix_video_still_boxes_del_keys``), and whether they reached
    :data:`FUZZY_CANDIDATES_MAX`."""
    rows = await session.execute(
        _VIDEO_NEAR_KEYS, {'key': key, 'edits': max_edits, 'cap': FUZZY_CANDIDATES_MAX}
    )
    keys = sorted(str(r.k) for r in rows)
    return keys, len(keys) >= FUZZY_CANDIDATES_MAX


async def video_fragment_keys(session: AsyncSession, fragment: str) -> tuple[list[str], bool]:
    """The look-alike keys of the plate readings of videos that hold ``fragment`` (``op_video_plate_fragment_keys``:
    ``ix_video_still_boxes_key_trgm``), and whether they reached :data:`FUZZY_CANDIDATES_MAX`."""
    rows = await session.execute(
        _VIDEO_FRAGMENT_KEYS, {'frag': fragment, 'cap': FUZZY_CANDIDATES_MAX}
    )
    keys = sorted(str(r.k) for r in rows)
    return keys, len(keys) >= FUZZY_CANDIDATES_MAX


_PROBE_TAIL = (
    'SELECT count(*) AS n, count(i.item_key) AS visible, '
    "coalesce(array_agg(i.item_key ORDER BY i.item_key DESC) FILTER (WHERE i.item_key IS NOT NULL), '{}') "
    'AS keys FROM tk LEFT JOIN items i ON i.item_key = tk.item_key'
)
_FRAGMENT_PROBE = text(
    'WITH tk AS MATERIALIZED (SELECT k.item_key FROM txt.fragment_items(:frag, :cap) '
    f'AS k(item_key)) {_PROBE_TAIL}'  # nosec B608  constant fragments; values are bound
)
_WORD_PROBE = text(
    'WITH tk AS MATERIALIZED (SELECT k.item_key FROM txt.word_items(:words, :cap) '
    f'AS k(item_key)) {_PROBE_TAIL}'  # nosec B608  constant fragments; values are bound
).bindparams(bindparam('words', type_=ARRAY(Text())))

WORD_PROBE_MIN_LENGTH: Final = 3
"""A query whose longest word is shorter has no trigram to read: ``txt.word_items`` refuses it."""


class TextIsolationFaultError(RuntimeError):
    """The text copy named an item the bound project cannot see (15b section 8, step 1)."""


def _visible_keys(row: Any, what: str) -> tuple[int, ...] | None:
    if int(row.n) > int(row.visible):
        msg = f'text_isolation_fault: the {what} copy named an item outside the project'
        raise TextIsolationFaultError(msg)
    return None if int(row.n) >= FUZZY_CANDIDATES_MAX else tuple(int(k) for k in row.keys)


async def fragment_item_keys(session: AsyncSession, frag: str) -> tuple[int, ...] | None:
    """The route probe of a fragment: the visible item keys of ``txt.fragment_items`` (X7), newest
    first, or ``None`` when it named :data:`FUZZY_CANDIDATES_MAX` items (the list cap plus one), so
    the caller takes the per-item test instead.

    Raises:
        TextIsolationFaultError: a key of the copy does not join to ``items`` of this project.
    """
    row = (
        await session.execute(_FRAGMENT_PROBE, {'frag': frag, 'cap': FUZZY_CANDIDATES_MAX})
    ).one()
    return _visible_keys(row, 'fragment')


async def word_item_keys(session: AsyncSession, words: Sequence[str]) -> tuple[int, ...] | None:
    """The route probe of an item-text query (X25, through ``txt.word_items``): the visible item
    keys, newest first, or ``None`` when the caller takes the per-item test instead: the longest
    word is under :data:`WORD_PROBE_MIN_LENGTH` characters (nothing is asked) or the probe named
    :data:`FUZZY_CANDIDATES_MAX` items.

    Raises:
        TextIsolationFaultError: a key of the copy does not join to ``items`` of this project.
    """
    if max(map(len, words)) < WORD_PROBE_MIN_LENGTH:
        return None
    row = (
        await session.execute(_WORD_PROBE, {'words': list(words), 'cap': FUZZY_CANDIDATES_MAX})
    ).one()
    return _visible_keys(row, 'word')


_BOX_TEXT_FOLD = text(
    'SELECT b.text_fold FROM items i JOIN box_state b ON b.item_key = i.item_key '
    'WHERE i.crop_id = :crop AND b.box_id = :box'
)


async def box_text_fold(session: AsyncSession, crop_id: uuid.UUID, box_id: str) -> str | None:
    """The folded text of box ``box_id`` of the item ``crop_id`` of the bound project, or ``None``
    when there is no such box or it has no text. By the item's unique ``crop_id`` and
    ``uq_box_state_item_box``: one row."""
    row = (await session.execute(_BOX_TEXT_FOLD, {'crop': crop_id, 'box': box_id})).first()
    return None if row is None else row.text_fold


async def put_box_text(session: AsyncSession, changed: Collection[int]) -> None:
    """Copy the folded box texts of the ``changed`` items from ``box_state`` into the fragment copy:
    the item's ``text_fold`` values joined by a space in box id order; an item with no text left
    loses its copy row. Runs after ``box_state`` is written, in the same transaction."""
    keys = sorted(set(changed))
    for start in range(0, len(keys), PUT_CHUNK):
        await session.execute(_PUT_BOX_TEXT, {'changed': keys[start : start + PUT_CHUNK]})


async def count_box_text(
    session: AsyncSession, item_keys: Sequence[int] | None, cap: int = COUNT_CAP
) -> int:
    """How many of the bound project's fragment-copy rows (``txt.item_box_text``) belong to ``item_keys``
    (every row of the project when ``None``), at most ``cap`` per call: a read through
    ``txt.box_text_count``, the one function of the copy that counts; one call per :data:`PUT_CHUNK` keys."""
    if item_keys is None:
        return int(
            (await session.execute(_BOX_TEXT_COUNT, {'keys': None, 'cap': cap})).scalar_one()
        )
    keys = sorted(set(item_keys))
    found = 0
    for start in range(0, len(keys), PUT_CHUNK):
        part = keys[start : start + PUT_CHUNK]
        found += int(
            (await session.execute(_BOX_TEXT_COUNT, {'keys': part, 'cap': cap})).scalar_one()
        )
    return found


async def put_line_text(session: AsyncSession, words: Mapping[int, str | None]) -> None:
    """Set each item's word copy to ``words[k]`` (its search tokens joined by a space; ``None``
    removes the item's copy row)."""
    keys = sorted(words)
    for start in range(0, len(keys), PUT_CHUNK):
        part = keys[start : start + PUT_CHUNK]
        await session.execute(_PUT_LINE_TEXT, {'keys': part, 'words': [words[k] for k in part]})


async def insert_text_lines(session: AsyncSession, rows: Sequence[Mapping[str, Any]]) -> None:
    """Insert ``text_lines`` rows, one multi-row ``INSERT ... VALUES (...), (...)`` per
    :data:`LINE_INSERT_CHUNK` rows. A list of parameter sets is a driver ``executemany``, which the
    server runs as one statement per row (SQLAlchemy 2.0 ``Insert.values``, "Multiple values"). Every
    row names the same columns."""
    for start in range(0, len(rows), LINE_INSERT_CHUNK):
        await session.execute(
            insert(TextLine).values(list(rows[start : start + LINE_INSERT_CHUNK]))
        )


async def replace_item_lines(
    session: AsyncSession,
    project_id: uuid.UUID,
    analyser_id: int,
    lines: Mapping[int, Sequence[dict[str, Any]]],
) -> None:
    """Replace each item's crop OCR lines (``text_lines`` rows with its ``item_key``) with ``lines``
    (the shape of :func:`~src.domain.item_text.item_text_lines`, in reading order) and its word copy
    with their search tokens (:func:`~src.domain.item_text.item_text_tokens`); an item read with no
    line keeps none. Whole-photo lines (``item_key`` NULL) are not touched."""
    if not lines:
        return
    keys = sorted(lines)
    await session.execute(delete(TextLine).where(any_of(TextLine.item_key, keys)))
    photos = dict(
        (
            await session.execute(
                select(Item.item_key, Item.photo_key).where(any_of(Item.item_key, keys))
            )
        )
        .tuples()
        .all()
    )
    rows = [
        {
            'project_id': project_id,
            'photo_key': photos[k],
            'item_key': k,
            'analyser_id': analyser_id,
            'seq': seq,
            'text': ln['text'],
            'box_norm': list(ln['box_norm']),
            'rec_score': ln.get('confidence'),
            'rel_height': ln.get('rel_height'),
        }
        for k in keys
        if k in photos
        for seq, ln in enumerate(lines[k])
    ]
    if rows:
        await insert_text_lines(session, rows)
    words = {k: ' '.join(item_text_tokens(lines[k])) or None for k in keys if k in photos}
    await put_line_text(session, words)


__all__ = [
    'COUNT_CAP',
    'LINE_INSERT_CHUNK',
    'PUT_CHUNK',
    'count_box_text',
    'insert_text_lines',
    'put_box_text',
    'put_line_text',
    'put_photo_text',
    'replace_item_lines',
]


async def put_photo_text(
    session: AsyncSession,
    project_id: uuid.UUID,
    analyser_id: int,
    lines: Mapping[int, Sequence[Mapping[str, Any]]],
) -> None:
    """Replace each photo's whole-photo OCR lines (``text_lines`` rows with no ``item_key``) with
    ``lines`` (``text``, ``box_norm``, ``polygon``, ``det_score``, ``rec_score`` in reading order,
    numbered by their place in the list): the old lines are deleted by ``ix_text_lines_photo_key``,
    the new ones inserted in one statement. The crop lines of the photo's items are not touched.
    The caller refreshes the photo's search row (:mod:`src.db.repos.search_copy`)."""
    keys = sorted(lines)
    if not keys:
        return
    await session.execute(
        delete(TextLine).where(
            TextLine.project_id == project_id,
            any_of(TextLine.photo_key, keys),
            TextLine.item_key.is_(None),
        )
    )
    rows = [
        {
            'project_id': project_id,
            'photo_key': key,
            'item_key': None,
            'analyser_id': analyser_id,
            'seq': seq,
            'text': ln['text'],
            'box_norm': list(ln['box_norm']),
            'polygon': None if ln.get('polygon') is None else list(ln['polygon']),
            'det_score': ln.get('det_score'),
            'rec_score': ln.get('rec_score'),
        }
        for key in keys
        for seq, ln in enumerate(lines[key])
    ]
    await insert_text_lines(session, rows)
