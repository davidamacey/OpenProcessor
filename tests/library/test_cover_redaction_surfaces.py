"""Every in-app picture that stands for a photo carries what is drawn over it: a collection's cover, a print slot, a
person's cover (a face crop). One builder test for each family; the pages' batched reads are proved in
``tests/services/test_cover_redaction.py`` and the lists in their own files."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import library_albums, library_event_reads as event_reads, print_documents
from src.db.repos.library_people_reads import PersonRow
from src.db.repos.photo_reads import PictureRef
from src.domain.print_geometry import load_catalogue
from src.schemas.curation.privacy_display import RedactBox
from src.services.library import albums, event_lists
from src.services.library.meanings import browse
from src.services.library.memories import detail
from src.services.library.memories.shown_titles import ShownTitles
from src.services.library.people import listing
from src.services.library.prints import served
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.queries.item_filter.scope import FilterScope
    from src.db.repos.meaning_reads import MeaningRow


FACE = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])
COVERED = PhotoRedaction((FACE,))
PENDING = PhotoRedaction(pending=True)
IMAGE = uuid.UUID(int=4).hex
PICTURE = PictureRef(IMAGE, 'abc123def456')


def _album(cover: str | None) -> library_albums.AlbumRow:
    return library_albums.AlbumRow(
        7, str(uuid.UUID(int=7)), 'Trip', None, None, 3, 1, False, 'active', None, cover, 'ab12'
    )


def test_an_album_card_carries_the_boxes_of_its_cover_and_a_card_with_no_cover_none() -> None:
    covered = albums.wire_of(_album(IMAGE), {IMAGE: COVERED})
    assert (covered.redact, covered.redact_pending) == ([FACE], False)
    pending = albums.wire_of(_album(IMAGE), {IMAGE: PENDING})
    assert (pending.redact, pending.redact_pending) == ([], True)
    empty = albums.wire_of(_album(None), {})
    assert (empty.cover_url, empty.redact, empty.redact_pending) == (None, [], False)


def test_an_album_whose_cover_was_not_asked_for_is_a_bug_not_a_shown_picture() -> None:
    with pytest.raises(KeyError):
        albums.wire_of(_album(IMAGE), {})


def test_an_event_card_carries_the_boxes_of_its_cover() -> None:
    row = event_reads.EventRow(
        3,
        uuid.UUID(int=3),
        'event',
        dt.datetime.fromisoformat('2026-06-13T10:00:00'),
        dt.datetime.fromisoformat('2026-06-13T18:00:00'),
        None,
    )
    summary = event_reads.MemberSummary(3, 8, 55)
    card = event_lists._card(row, summary, {55: PICTURE}, {55: COVERED}, 'en', named=True)
    assert (card.cover_url is not None, card.redact, card.redact_pending) == (True, [FACE], False)
    pending = event_lists._card(row, summary, {55: PICTURE}, {55: PENDING}, 'en', named=True)
    assert pending.redact_pending


def _memory_row() -> Any:
    return SimpleNamespace(
        entity_id=uuid.UUID(int=9),
        kind='trip',
        name='Lisbon',
        subtitle=None,
        description=None,
        period_start=dt.date(2026, 6, 10),
        period_end=dt.date(2026, 6, 14),
        mood=None,
        state='suggested',
        seen_at=None,
        stage='ready',
        n_new_photos=0,
    )


def test_a_memory_card_carries_the_boxes_of_its_cover() -> None:
    card = detail.memory_card(_memory_row(), ShownTitles(None), 4, PICTURE, COVERED)
    assert (card.redact, card.redact_pending) == ([FACE], False)
    assert detail.memory_card(_memory_row(), ShownTitles(None), 4, PICTURE, PENDING).redact_pending


@pytest.mark.asyncio
async def test_the_covers_of_a_page_of_things_are_read_once_with_their_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def cover_photos(*_a: Any) -> dict[int, int]:
        return {1: 55, 2: 56, 3: 57}

    async def pin_pictures(_s: Any, keys: list[int]) -> dict[int, PictureRef]:
        return {k: PictureRef(uuid.UUID(int=k).hex, 'abc123def456') for k in keys if k != 57}

    async def covers_by_key(_s: Any, _p: Any, keys: Any) -> dict[int, PhotoRedaction]:
        asked.append(sorted(keys))
        return {55: COVERED, 56: PENDING}

    class Built:
        where: tuple[str, ...] = ()
        params: dict[str, Any] = {}

    monkeypatch.setattr(browse.reads, 'cover_photos', cover_photos)
    monkeypatch.setattr(browse.photo_reads, 'pin_pictures', pin_pictures)
    monkeypatch.setattr(browse, 'covers_by_key', covers_by_key)
    monkeypatch.setattr(browse.query, 'build', lambda *_a, **_k: Built())
    rows = [SimpleNamespace(entity_key=k) for k in (1, 2, 3)]
    got = await browse._covers(
        fake_session(), uuid.uuid4(), cast('FilterScope', None), cast('Sequence[MeaningRow]', rows)
    )
    assert asked == [[55, 56]], 'one read, for the covers that have a picture'
    assert got[1][1] == COVERED
    assert got[2][1].pending
    assert 3 not in got


def _slot(**over: Any) -> dict[str, Any]:
    slot = {
        'slot_id': 's1',
        'photo_key': 5,
        'box_mm': [0, 0, 100, 100],
        'crop': [0, 0, 1, 1],
        'fit': 'fill',
        'ppi': 300,
        'ppi_level': 'ok',
        'locked': False,
    }
    slot.update(over)
    return slot


def _standing(redaction: PhotoRedaction, *, printable: bool = True) -> served.Standing:
    keys = {5} if printable else set()
    return served.Standing(
        members={5}, eligible=keys, pictures={5: PICTURE} if printable else {},
        redactions={5: redaction} if printable else {}, base='/p',
    )  # fmt: skip


def test_a_print_slot_carries_the_boxes_of_its_photo_and_a_stale_slot_none() -> None:
    slot = served.served_slot(_slot(), _standing(COVERED))
    assert (slot.thumb_url is not None, slot.redact, slot.redact_pending) == (True, [FACE], False)
    assert served.served_slot(_slot(), _standing(PENDING)).redact_pending
    stale = served.served_slot(_slot(), _standing(COVERED, printable=False))
    assert (stale.thumb_url, stale.redact, stale.redact_pending) == (None, [], False)


def test_a_print_card_carries_the_boxes_of_its_cover() -> None:
    catalogue = load_catalogue()
    profile = catalogue.profiles[0]
    row = print_documents.CardRow(
        1, 'p1', 'book', 'Summer', 'draft', 24, 5, None,
        dt.datetime(2026, 12, 4, tzinfo=dt.UTC), dt.datetime(2026, 12, 4, tzinfo=dt.UTC), 60, None,
        profile.profile_id, profile.page_size_ids[0],
    )  # fmt: skip
    card = served.served_card(row, PICTURE, COVERED, '/p')
    assert (card.cover_url is not None, card.redact) == (True, [FACE])
    assert served.served_card(row, None, PhotoRedaction(), '/p').redact == []


def _person(*, cover: bool = True) -> PersonRow:
    face = uuid.UUID(int=8) if cover else None
    return PersonRow(
        1, uuid.UUID(int=2), 'Ana', False, 3, 1, 'named', face, 'abc123def456' if cover else None
    )


def test_a_person_cover_is_a_face_crop_so_it_is_not_served_while_faces_are_covered() -> None:
    shown = listing.card_of(_person(), faces_covered=False)
    assert shown.cover_url is not None
    covered = listing.card_of(_person(), faces_covered=True)
    assert covered.cover_url is None
    assert listing.card_of(_person(cover=False), faces_covered=False).cover_url is None
