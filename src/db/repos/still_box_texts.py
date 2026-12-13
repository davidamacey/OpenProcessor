"""The readings of a video's plate boxes: one row per ``region`` still box and reader, and the folded reading each box
carries (plan 15 section 4.3).

A reading is a ``still_box_texts`` row (general like ``box_texts``: the reader, its text, its confidence and its tier,
under the analyser that made it); the folded reading, the one the two-reader rule of photos
(:mod:`src.domain.text_consensus`) picks, is written on the box itself (``video_still_boxes.text`` and its fold, tier,
choice, disagreement, reader and lowest character confidence), where the search keys are generated from it.

Every function takes a session inside ``project_tx`` and sends one statement per table, by key set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, REAL, BigInteger, Boolean, Text, bindparam, text

from src.db.models.library_video import StillBoxText
from src.db.repos.upserts import upsert_distinct


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class ReadingRow:
    """One reader's reading of one plate box."""

    still_box_key: int
    reader: str
    analyser_id: int
    text: str | None
    text_raw: str | None
    confidence: float | None
    conf_char_min: float | None
    tier: str | None


@dataclass(frozen=True)
class FoldedReading:
    """The reading a plate box carries after the readers' rule: the text, its fold, tier, choice, whether the readers
    disagree, the reader's model name and its lowest character confidence."""

    still_box_key: int
    text: str
    text_fold: str
    tier: str | None
    choice: str | None
    disagreement: bool | None
    reader: str | None
    conf_char_min: float | None


async def store_readings(
    session: AsyncSession, project: uuid.UUID, readings: Sequence[ReadingRow]
) -> None:
    """Write the readings in one statement (a box and reader read again replace their row, a row that holds the same
    values is not touched)."""
    if not readings:
        return
    await upsert_distinct(
        session,
        StillBoxText,
        [
            {
                'still_box_key': r.still_box_key,
                'reader': r.reader,
                'project_id': project,
                'analyser_id': r.analyser_id,
                'text': r.text,
                'text_raw': r.text_raw,
                'confidence': r.confidence,
                'conf_char_min': r.conf_char_min,
                'tier': r.tier,
            }
            for r in readings
        ],
        key=('still_box_key', 'reader'),
    )


_FOLD = text(
    'UPDATE video_still_boxes b SET text = u.text, text_fold = u.text_fold, text_tier = u.tier, '
    'text_choice = u.choice, text_disagreement = u.disagreement, text_reader = u.reader, '
    'text_conf_char_min = u.conf_char_min '
    'FROM unnest(:keys, :texts, :folds, :tiers, :choices, :disagreements, :readers, :conf_mins) '
    'AS u(key, text, text_fold, tier, choice, disagreement, reader, conf_char_min) '
    "WHERE b.still_box_key = u.key AND b.source = 'region'"
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('texts', type_=ARRAY(Text())),
    bindparam('folds', type_=ARRAY(Text())),
    bindparam('tiers', type_=ARRAY(Text())),
    bindparam('choices', type_=ARRAY(Text())),
    bindparam('disagreements', type_=ARRAY(Boolean())),
    bindparam('readers', type_=ARRAY(Text())),
    bindparam('conf_mins', type_=ARRAY(REAL())),
)


async def fold_readings(session: AsyncSession, folded: Sequence[FoldedReading]) -> None:
    """Write the folded reading on each plate box: one ``UPDATE ... FROM unnest`` by the primary key of
    ``video_still_boxes``. A box with no valid reading is not in ``folded`` and keeps the empty text it was inserted
    with."""
    if not folded:
        return
    await session.execute(
        _FOLD,
        {
            'keys': [f.still_box_key for f in folded],
            'texts': [f.text for f in folded],
            'folds': [f.text_fold for f in folded],
            'tiers': [f.tier for f in folded],
            'choices': [f.choice for f in folded],
            'disagreements': [f.disagreement for f in folded],
            'readers': [f.reader for f in folded],
            'conf_mins': [f.conf_char_min for f in folded],
        },
    )


__all__ = ['FoldedReading', 'ReadingRow', 'fold_readings', 'store_readings']
