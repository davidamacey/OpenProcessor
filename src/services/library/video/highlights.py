"""A video's highlight: the span the app chose (3 to 15 seconds), served on the video page.

The span is written by the highlight job (kind ``library_video_highlight``) into
``video_highlights``. A highlight is a created output, so the page shows it only while the library's created rules
keep the video (a person rule enabled after the job ran hides it, as it hides a memory).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import video_highlight_reads as reads
from src.domain.video_words import HIGHLIGHT_REASON_WORDS, highlight_words
from src.schemas.curation.library_video_analysis import MAX_HIGHLIGHT_REASONS, VideoHighlight
from src.services.library.exclusion_filters import created_photo_keys


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope


def highlight_wire(span: reads.HighlightSpan) -> VideoHighlight:
    """One stored span as served: the reason codes as sentences (a code with no sentence is left out)."""
    return VideoHighlight(
        start_s=span.start_s,
        end_s=span.end_s,
        score=span.score,
        reasons=[HIGHLIGHT_REASON_WORDS[r] for r in span.reasons if r in HIGHLIGHT_REASON_WORDS][
            :MAX_HIGHLIGHT_REASONS
        ],
        words=highlight_words(span.start_s, span.end_s),
    )


async def highlight_view(
    session: AsyncSession, project: uuid.UUID, scope: FilterScope, photo_key: int
) -> VideoHighlight | None:
    """The video's highlight, or ``None`` when none was chosen or the created rules leave the video out. The
    session is inside ``project_tx``."""
    found = (await reads.spans_of(session, project, [photo_key])).get(photo_key)
    if found is None or not await created_photo_keys(session, scope, [photo_key]):
        return None
    return highlight_wire(found)
