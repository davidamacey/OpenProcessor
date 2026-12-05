"""What a near-duplicate group member shows: its picture, class, holdout state and pin.

A member id is an image id at the image level and an item (crop) id at the item level. A picture is
a served URL of the id and the cache key of the photo's content, read for the page's members in one
statement (:func:`cache_keys`); the class and the holdout state come from one read of the record per
group (:func:`src.db.repos.near_dup.member_facts`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import photo_reads
from src.domain import near_dup as rules
from src.schemas.curation import near_duplicates as wire
from src.services.curation.image_facts import member_thumbnail_url, stored_file_name
from src.services.library.photo_detail import file_format


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.duplicate_verdicts import VerdictRow
    from src.db.repos.near_dup import MemberFacts


async def cache_keys(
    session: AsyncSession, project: uuid.UUID, level: str, member_ids: Sequence[str]
) -> dict[str, str]:
    """``{member id: cache key of its photo's content}``: one statement for the image level (by the
    photo's wire id) or the item level (by the crop id); a member that is gone is absent."""
    if level == 'image':
        pictures = await photo_reads.pictures_by_image_id(session, project, member_ids)
        return {member: p.cache_key for member, p in pictures.items()}
    return await photo_reads.crop_cache_keys(session, project, member_ids)


def thumbnail_url(level: str, member_id: str, key: str) -> str:
    """The served picture of a member, under the bound project."""
    return member_thumbnail_url(project_api_base(), level, member_id, key)


def pins_to(representative_id: str, verdicts: Sequence[VerdictRow]) -> dict[str, wire.NearDupPin]:
    """``member_id -> pin`` for every live verdict between a member and the representative; the
    verdicts come newest first, so the newest on a pair wins."""
    pins: dict[str, wire.NearDupPin] = {}
    for v in verdicts:
        other = v.second if v.first == representative_id else v.first
        if representative_id in (v.first, v.second):
            pins.setdefault(other, wire.NearDupPin(id=str(v.verdict_id), kind=v.decision))
    return pins


def similarity(cosine: float, cut: float) -> wire.NearDupSimilarity:
    """A member's plain similarity to the representative, from the cut its run grouped at."""
    band = rules.similarity_band(cosine, cut)
    return wire.NearDupSimilarity(
        band=band, words=rules.SIMILARITY_WORDS[band], percent=rules.similarity_percent(cosine)
    )


def photo_facts(level: wire.Level, fact: MemberFacts | None) -> wire.NearDupPhotoFacts | None:
    """The facts that decide a keep, of an image member whose photo was read; none at the item level."""
    photo = None if fact is None or level != 'image' else fact.photo
    if photo is None:
        return None
    name = stored_file_name(photo.source_identifier, photo.storage_key)
    taken = photo.taken_local
    return wire.NearDupPhotoFacts(
        file_name=name,
        file_format=file_format(name),
        width=photo.width,
        height=photo.height,
        size_bytes=photo.size_bytes,
        taken_local=None if taken is None else taken.isoformat(),
        edited=photo.edited,
    )


def member_view(
    level: wire.Level,
    row: tuple[str, bool, float],
    facts: Mapping[str, MemberFacts],
    pins: Mapping[str, wire.NearDupPin],
    keys: Mapping[str, str],
    *,
    cut: float | None,
) -> wire.NearDupMemberView:
    """One member as the page draws it; a member whose facts are gone shows no class or image."""
    member_id, is_representative, cosine = row
    fact = facts.get(member_id)
    return wire.NearDupMemberView(
        member_id=member_id,
        is_representative=is_representative,
        cosine_to_rep=cosine,
        similarity=None if is_representative or cut is None else similarity(cosine, cut),
        photo=photo_facts(level, fact),
        thumbnail_url=thumbnail_url(level, member_id, keys[member_id]),
        image_id=None if fact is None else fact.image_id,
        crop_id=member_id if level == 'item' else None,
        class_name=None if fact is None else fact.class_name,
        in_holdout=fact is not None and fact.in_holdout,
        decision=pins.get(member_id),
    )
