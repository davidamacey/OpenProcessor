"""What the viewer and the compare view say about a photo's faces and its focus grid, as served facts (plan 17 sections
3.3, 5 and 6): why it is soft, and how many of its main faces smile.

The reads are for a few photos at once (the expression counts by primary key, the focus grids, the faces and main
detections), never one per photo. The faces are read only while ``faces_shown`` is true
(:func:`~src.services.library.viewer_facts.faces_are_shown`, the same answer as
:func:`~src.services.library.expressions_access.served`): with faces off or covered in the app no smile fact is
served and the cause is judged from the main detection alone. There is no eyes fact: the eyes rows missed their
bars (plan 17 section 3.3), so closed eyes decide only the best-pick tier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_memory_reads as traits_reads
from src.domain.compare_facts import Fact, quality_facts
from src.schemas.curation.library_photo_detail import CompareFact
from src.services.library import blur_causes, culling_profile


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.blur_cause import Cause


@dataclass(frozen=True)
class Quality:
    """The expression count ``(smiling, judged)`` and the blur cause of one photo; ``None`` is not known."""

    smiles: tuple[int, int] | None
    cause: Cause | None

    def facts(self) -> list[Fact]:
        return quality_facts(self.smiles, self.cause)


def wire_facts(facts: Sequence[Fact]) -> list[CompareFact]:
    """The facts as the wire serves them."""
    return [CompareFact(label=f.label, value=f.value, text=f.text) for f in facts]


async def quality_of(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    faces_shown: bool,
) -> dict[int, Quality]:
    """The quality of each photo asked about (a key is always in the answer). Inside ``project_tx``."""
    counts = (
        {
            t.photo_key: (t.smiling_faces, t.judged_faces)
            for t in await traits_reads.face_traits(session, project, photo_keys)
        }
        if faces_shown
        else {}
    )
    blur_max = await culling_profile.blur_limit(session, project)
    causes = (
        await blur_causes.causes_of(session, project, photo_keys, blur_max, faces_shown=faces_shown)
        if blur_max
        else {}
    )
    return {k: Quality(counts.get(k), causes.get(k)) for k in photo_keys}
