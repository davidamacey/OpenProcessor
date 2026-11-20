"""What a near-duplicate group member shows: its picture, class, holdout state and pin.

A member id is an image id at the image level and an item (crop) id at the item level. Pictures
are served URLs derived from the id (no lookup); the class and the holdout state come from one
read of the record per group (:func:`src.db.repos.near_dup.member_facts`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.schemas.curation import near_duplicates as wire


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.db.repos.duplicate_verdicts import VerdictRow
    from src.db.repos.near_dup import MemberFacts


def thumbnail_url(level: wire.Level, member_id: str) -> str:
    """The served picture: an image thumbnail (``GET /images/{id}/thumbnail``) or a crop thumbnail."""
    kind = 'images' if level == 'image' else 'crops'
    return f'{project_api_base()}/{kind}/{member_id}/thumbnail'


def pins_to(representative_id: str, verdicts: Sequence[VerdictRow]) -> dict[str, wire.NearDupPin]:
    """``member_id -> pin`` for every live verdict between a member and the representative; the
    verdicts come newest first, so the newest on a pair wins."""
    pins: dict[str, wire.NearDupPin] = {}
    for v in verdicts:
        other = v.second if v.first == representative_id else v.first
        if representative_id in (v.first, v.second):
            pins.setdefault(other, wire.NearDupPin(id=str(v.verdict_id), kind=v.decision))
    return pins


def member_view(
    level: wire.Level,
    row: tuple[str, bool, float],
    facts: Mapping[str, MemberFacts],
    pins: Mapping[str, wire.NearDupPin],
) -> wire.NearDupMemberView:
    """One member as the page draws it; a member whose facts are gone shows no class or image."""
    member_id, is_representative, cosine = row
    fact = facts.get(member_id)
    return wire.NearDupMemberView(
        member_id=member_id,
        is_representative=is_representative,
        cosine_to_rep=cosine,
        thumbnail_url=thumbnail_url(level, member_id),
        image_id=None if fact is None else fact.image_id,
        crop_id=member_id if level == 'item' else None,
        class_name=None if fact is None else fact.class_name,
        in_holdout=fact is not None and fact.in_holdout,
        decision=pins.get(member_id),
    )
