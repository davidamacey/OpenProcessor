"""What the re-analysis of videos reads: the choice each video stores, the analysed videos that lack a stage, the
refusals the nightly pass may re-open, and how many videos wait on each refusal.

Every function takes a session inside ``project_tx``. Statements and their indexes (plan tests as the app role:
``tests/db/test_video_reanalysis_plans.py``): a video's choice by ``uq_library_videos_photo``; the videos that lack
a stage in keyset pages of ``photo_key`` on the same index with the ledger probed by its primary key; the refusals
by ``ix_analysis_ledger_reopen`` (the partial index keyed on the re-openable reasons), one page of one kind at a
time; the counts by the same index. A list is a keyset page of a bounded size, never ``OFFSET``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import ARRAY, BigInteger, Text, bindparam, text

from src.domain.video_analysis import REOPEN_REASONS


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SKIPPED_KIND: Final = 'video_reanalysis'
"""The ledger kind of a video an automatic re-analysis left alone because it would drop stored outputs."""
WOULD_DROP: Final = 'would_drop_outputs'
ANALYSIS_KIND: Final = 'video_analysis'
_REASON_LIST: Final = ', '.join(f"'{reason}'" for reason in REOPEN_REASONS)
"""The reasons as SQL literals: the partial index ``ix_analysis_ledger_reopen`` is used only when the statement's own
predicate is the index's, and a bound array is not provably inside it."""


@dataclass(frozen=True)
class VideoChoiceRow:
    """A video and what it stores about its analysis: the choice it asked for, and what its stored frames were made
    with (``None`` for a video not analysed yet or analysed before choices were recorded)."""

    photo_key: int
    image_id: uuid.UUID
    requested_choice: Any
    analysed_choice: Any
    analysed_stages: list[str] | None
    sample_every_s: float | None
    analysed_to_s: float | None
    reanalyse_from_zero: bool
    confirmed_losses: Any
    refusal_basis: str | None
    reason: str | None = None
    """The ledger reason, for the rows :func:`reopenable` reads; ``None`` for the other reads."""


_CHOICE_COLUMNS = (
    'ph.photo_key, ph.image_id, v.requested_choice, v.analysed_choice, v.analysed_stages, '
    'v.sample_every_s, v.analysed_to_s, v.reanalyse_from_zero, v.confirmed_losses, '
    'v.refusal_basis'
)
_CHOICES_OF = text(
    f'SELECT {_CHOICE_COLUMNS} FROM library_videos v '  # nosec B608  constant fragment
    'JOIN photos ph ON ph.photo_key = v.photo_key '
    'WHERE v.project_id = :project AND v.photo_key = ANY(:keys) ORDER BY v.photo_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_MISSING_STAGE = text(
    f'SELECT {_CHOICE_COLUMNS} FROM library_videos v '  # nosec B608  constant fragment
    'JOIN photos ph ON ph.photo_key = v.photo_key '
    'JOIN photo_state s ON s.photo_key = v.photo_key AND s.trashed_at IS NULL '
    'WHERE v.project_id = :project AND v.photo_key > :after AND v.analysed_at IS NOT NULL '
    'AND NOT v.reanalyse_from_zero AND v.requested_choice IS NULL '
    'AND NOT (v.analysed_stages @> ARRAY[CAST(:stage AS text)]) '
    'AND NOT coalesce((SELECT true FROM analysis_ledger l WHERE l.photo_key = v.photo_key '
    "AND l.kind = :skipped AND l.state = 'skipped' AND l.reason = :would_drop LIMIT 1), false) "
    'ORDER BY v.photo_key LIMIT :n'
)
_REOPEN = text(
    f'SELECT {_CHOICE_COLUMNS}, l.reason FROM analysis_ledger l '  # nosec B608  constant fragment
    'JOIN library_videos v ON v.photo_key = l.photo_key '
    'JOIN photos ph ON ph.photo_key = l.photo_key '
    "WHERE l.project_id = :project AND l.kind = :kind AND l.state IN ('failed', 'skipped') "
    f'AND l.reason IN ({_REASON_LIST}) AND l.photo_key > :after '  # nosec B608  constant fragment
    'ORDER BY l.photo_key LIMIT :n'
)
_WAITING = text(
    'SELECT l.reason, count(*) AS videos FROM analysis_ledger l '
    'WHERE l.project_id = :project AND l.kind = ANY(:kinds) '
    f"AND l.state IN ('failed', 'skipped') AND l.reason IN ({_REASON_LIST}) "  # nosec B608  constant fragment
    'GROUP BY l.reason'
).bindparams(bindparam('kinds', type_=ARRAY(Text())))


def _rows(rows: Any) -> list[VideoChoiceRow]:
    return [VideoChoiceRow(*r) for r in rows]


async def choices_of(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[VideoChoiceRow]:
    """The stored choice of each of ``photo_keys`` that is a video of the library, by key (one statement)."""
    if not photo_keys:
        return []
    rows = await session.execute(_CHOICES_OF, {'project': project, 'keys': sorted(set(photo_keys))})
    return _rows(rows)


async def videos_missing_stage(
    session: AsyncSession, project: uuid.UUID, stage: str, after: int, limit: int
) -> list[VideoChoiceRow]:
    """Up to ``limit`` analysed videos not in the trash after ``after`` (``photo_key``) that follow the library's
    choice (no choice of their own), are not flagged and whose stored stages lack ``stage``, and that no automatic
    pass already skipped. A video never analysed has no stored stages and is left out on purpose: its first analysis
    runs the default anyway."""
    rows = await session.execute(
        _MISSING_STAGE,
        {
            'project': project,
            'after': after,
            'stage': stage,
            'skipped': SKIPPED_KIND,
            'would_drop': WOULD_DROP,
            'n': limit,
        },
    )
    return _rows(rows)


async def reopenable(
    session: AsyncSession, project: uuid.UUID, kind: str, after: int, limit: int
) -> list[VideoChoiceRow]:
    """Up to ``limit`` videos after ``after`` whose ledger row of ``kind`` (:data:`ANALYSIS_KIND` or
    :data:`SKIPPED_KIND`) is a refusal a later night may re-open."""
    rows = await session.execute(
        _REOPEN, {'project': project, 'kind': kind, 'after': after, 'n': limit}
    )
    return _rows(rows)


async def waiting_by_reason(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """How many videos wait on each re-openable refusal, both kinds (one statement)."""
    rows = await session.execute(
        _WAITING, {'project': project, 'kinds': [ANALYSIS_KIND, SKIPPED_KIND]}
    )
    return {r.reason: int(r.videos) for r in rows}
