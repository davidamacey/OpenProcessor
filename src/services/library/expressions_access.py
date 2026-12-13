"""Whether a library serves what faces show (open or closed eyes, a smile) to the person (plan 17 section 3.7).

Two things stop it: face recognition off (``face_switch``: what was stored stays unserved until Purge faces) and a
faces action in the app other than ``show`` (plan 15: a covered face feeds no filter and no choice, as it is no
focus target and no overlay region). The filter (``library_scope(expressions=True)``) and the memories' shots read
this one answer, once per request or job.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain import people_words as words
from src.services.library import settings
from src.services.library.people import face_switch
from src.services.privacy.redact_boxes import surface_styles


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


async def refusal(session: AsyncSession, project: uuid.UUID) -> str | None:
    """The sentence that says why expressions are not served, or ``None`` while they are (inside ``project_tx``)."""
    values = await settings.read_values(session, project)
    off = face_switch.off_sentence(values)
    if off is not None:
        return off
    if 'face' in await surface_styles(session, project, 'in_app'):
        return words.EXPRESSIONS_COVERED
    return None


async def served(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether expressions are served for the library (inside ``project_tx``)."""
    return await refusal(session, project) is None
