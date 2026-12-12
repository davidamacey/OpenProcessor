"""What a phone read in a photo: stored as a second opinion, served beside the server's own values.

A hint is kept only for a photo in the phone's view (:func:`~src.services.phone.view.phone_view_keys`, the
rule every phone read applies); the others are dropped and counted. The payload was checked per kind when the
request was read (``phone_hints.check_hint``). A hint never changes a value the server computed: it has its
own table, and the photo's detail serves it after the server's values (:func:`served_hints`).

A hint follows the library's privacy switches (:mod:`src.domain.phone_hint_kinds`): a face quality hint is
kept and served only while face recognition is on for the library, a text hint only while its plate-text
mode is not ``off``; a switch that cannot be read counts as off. The purges of faces, of text and of plate
text remove what a switch turned off left behind.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from src.config import phone as settings
from src.config.env import EnvError
from src.core.logging import get_logger
from src.db.repos import phone_hints as repo
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain import phone_words
from src.domain.phone_hint_kinds import kept_kinds as kinds_for
from src.domain.video_track_time import iso_utc
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.phone import HintBatch, HintBatchAnswer
from src.schemas.curation.phone_hints import PhotoHint
from src.services.curation.plate_text_mode import project_mode
from src.services.library import query, settings as library_settings
from src.services.library.people.face_switch import faces_on
from src.services.phone import acks
from src.services.phone.view import phone_view_keys
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)


def hints_off() -> Exception:
    return rejection(409, 'hints_off', phone_words.FEATURE_REFUSAL_WORDS['hints_off'])


def _wire(image_id: str) -> str | None:
    """The wire form of a photo id, or ``None`` for text that is not one (that hint is dropped)."""
    try:
        return to_wire(to_uuid(image_id))
    except WireIdError:
        return None


async def kept_kinds(session: AsyncSession, project: uuid.UUID) -> frozenset[phone_words.HintKind]:
    """The kinds of hint the library keeps and serves now (the session is inside the project's ``project_tx``).

    Fails closed: a face switch that cannot be read (``EnvError``) drops the face kinds.
    """
    values = await library_settings.read_values(session, project)
    try:
        faces = faces_on(values)
    except EnvError:
        logger.warning('phone_hint_faces_switch_unreadable')
        faces = False
    return kinds_for(faces_on=faces, text_on=await project_mode(session, project) != 'off')


async def store(
    project: uuid.UUID, body: HintBatch, credential: uuid.UUID | None
) -> HintBatchAnswer:
    """Keep the hints of photos in the phone's view; the rest are dropped and counted.

    Raises:
        RequestRejectedError: 409 ``hints_off``; 404 ``device_not_found``.
    """
    if not settings.hints_enabled():
        raise hints_off()
    async with async_session_factory()() as session, project_tx(session, project):
        device = await acks.device_key(session, project, body.device_id, credential)
        keys = await photo_keys_by_image_id(
            session, project, [w for i in body.items if (w := _wire(i.image_id))]
        )
        scope = await query.library_scope(session, project)
        in_view = await phone_view_keys(session, scope, keys.values())
        allowed = await kept_kinds(session, project)
        kept: dict[tuple[int, str], dict[str, object]] = {}
        for item in body.items:
            key = keys.get(_wire(item.image_id) or '')
            if item.kind not in allowed:
                continue
            if key is not None and key in in_view:
                kept[(key, item.kind)] = {
                    'photo_key': key,
                    'kind': item.kind,
                    'model': item.model,
                    'payload': item.payload.model_dump(mode='json'),
                }
        await repo.upsert_hints(session, project, device, list(kept.values()))
    not_kept = sum(1 for i in body.items if i.kind not in allowed)
    return HintBatchAnswer(
        stored=len(kept),
        dropped=len(body.items) - len(kept),
        dropped_sentence=_dropped_sentence(not_kept, len(body.items) - not_kept - len(kept)),
    )


def _dropped_sentence(not_kept: int, not_in_view: int) -> str | None:
    """The served words for what was dropped: readings of a kind the library does not keep, photos out of the
    phone's view."""
    words = []
    if not_kept:
        words.append(phone_words.HINT_WORDS['hint_kind_not_kept'])
    if not_in_view:
        words.append(phone_words.HINT_WORDS['hint_photo_not_in_view'])
    return ' '.join(words) or None


async def served_hints(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> list[PhotoHint]:
    """The hints of one photo for its detail, only of the kinds the library keeps now (the session is inside
    the project's ``project_tx``)."""
    found = await repo.hints_of(session, [photo_key])
    if found:
        allowed = await kept_kinds(session, project)
        found = [h for h in found if h.kind in allowed]
    names = await repo.device_names(session, [h.device_key for h in found if h.device_key])
    return [
        PhotoHint.model_validate(
            {
                'kind': h.kind,
                'label': phone_words.HINT_KIND_WORDS[cast('phone_words.HintKind', h.kind)],
                'device': None if h.device_key is None else names.get(h.device_key),
                'model': h.model,
                'at': iso_utc(h.at),
                'payload': h.payload,
            }
        )
        for h in found
    ]
