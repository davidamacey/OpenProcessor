"""The photo fold over histories of claims: newest wins per field, a withdraw restores, revision counts.

Each case is a history of photo and media claims (and withdraws) over a capture row; the fold must give
the row a fresh rebuild would store.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from src.domain.claim_builders import withdraw_claim
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import (
    CaptureCorrected,
    Empty,
    FlagSet,
    Payload,
    PickSet,
    StackPickSet,
    TextSet,
)
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.fold_gallery_state import PhotoCaptureView, PhotoFileFacts, PhotoStateRow
from src.domain.fold_photo import fold_photo


OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)
WALL = datetime(2019, 5, 1, 12, 0, tzinfo=UTC).replace(tzinfo=None)
CAPTURE = PhotoCaptureView(
    taken_local=WALL,
    taken_utc=WALL - timedelta(hours=1),
    offset_minutes=60,
    time_source='exif_original',
    lat=38.7,
    lon=-9.1,
    title='From the file',
    caption='Read caption',
)
_PHOTO = {ClaimKind.CAPTURE_CORRECTED, ClaimKind.TEXT_SET}


class History:
    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def add(self, kind: ClaimKind, payload: Payload) -> int:
        subject_kind = SubjectKind.MEDIA if kind in _PHOTO else SubjectKind.PHOTO
        n = len(self.claims) + 1
        draft = ClaimDraft(
            ActorKind.HUMAN, 'api', OP, kind, Subject(subject_kind, photo_key=5), payload
        )
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def withdraw(self, claim_id: int) -> None:
        n = len(self.claims) + 1
        draft = withdraw_claim(claim_id, op_id=OP)
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))


def test_a_photo_with_no_capture_row_and_no_claim_folds_to_the_defaults_and_no_time() -> None:
    assert fold_photo(None, [], location_policy='store') == PhotoStateRow()


def test_with_no_claim_the_row_is_the_capture_read() -> None:
    row = fold_photo(CAPTURE, [], location_policy='store')
    assert (row.taken_local, row.taken_utc, row.time_source) == (
        WALL,
        WALL - timedelta(hours=1),
        'exif_original',
    )
    assert (row.lat, row.lon, row.location_source) == (38.7, -9.1, 'exif')
    assert (row.title, row.caption, row.revision) == ('From the file', 'Read caption', 0)


@pytest.mark.parametrize(
    ('kind', 'field'),
    [
        (ClaimKind.FAVOURITE_SET, 'favourite'),
        (ClaimKind.HIDDEN_SET, 'hidden'),
        (ClaimKind.ARCHIVED_SET, 'archived'),
    ],
)
def test_a_flag_newest_wins_and_a_withdraw_restores_the_older_value(
    kind: ClaimKind, field: str
) -> None:
    h = History()
    h.add(kind, FlagSet(value=True))
    assert getattr(fold_photo(CAPTURE, h.claims, location_policy='store'), field) is True
    newer = h.add(kind, FlagSet(value=False))
    assert getattr(fold_photo(CAPTURE, h.claims, location_policy='store'), field) is False
    h.withdraw(newer)
    row = fold_photo(CAPTURE, h.claims, location_policy='store')
    assert getattr(row, field) is True
    assert row.revision == 3  # two claims and the withdraw naming one


def test_a_later_edit_is_kept_after_an_earlier_undo() -> None:
    h = History()
    first = h.add(ClaimKind.PICK_SET, PickSet(value='reject'))
    h.add(ClaimKind.PICK_SET, PickSet(value='pick'))
    h.withdraw(first)
    assert fold_photo(CAPTURE, h.claims, location_policy='store').pick == 'pick'


STACK_A = uuid.UUID('00000000-0000-4000-8000-0000000000a1')
STACK_B = uuid.UUID('00000000-0000-4000-8000-0000000000b2')


def test_a_stack_pick_names_the_stack_and_the_newest_live_pick_decides() -> None:
    h = History()
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group is None
    first = h.add(ClaimKind.STACK_PICK_SET, StackPickSet(group_id=STACK_A))
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group == STACK_A
    second = h.add(ClaimKind.STACK_PICK_SET, StackPickSet(group_id=STACK_B))
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group == STACK_B
    h.withdraw(second)
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group == STACK_A
    h.withdraw(first)
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group is None


def test_a_cleared_stack_pick_ends_the_pick_and_its_withdraw_brings_the_pick_back() -> None:
    h = History()
    picked = h.add(ClaimKind.STACK_PICK_SET, StackPickSet(group_id=STACK_A))
    cleared = h.add(ClaimKind.STACK_PICK_SET, StackPickSet(group_id=None))
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group is None
    h.withdraw(cleared)
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group == STACK_A
    h.withdraw(picked)
    assert fold_photo(CAPTURE, h.claims, location_policy='store').stack_pick_group is None


def test_trash_is_the_time_of_the_trashing_claim_and_untrash_clears_it() -> None:
    h = History()
    trashed = h.add(ClaimKind.TRASHED, Empty())
    at = h.claims[-1].at
    assert fold_photo(None, h.claims, location_policy='store').trashed_at == at
    h.add(ClaimKind.UNTRASHED, Empty())
    assert fold_photo(None, h.claims, location_policy='store').trashed_at is None
    h2 = History()
    trashed = h2.add(ClaimKind.TRASHED, Empty())
    h2.withdraw(trashed)
    assert fold_photo(None, h2.claims, location_policy='store').trashed_at is None


def test_a_corrected_time_overrides_the_capture_and_takes_its_offset_when_it_gives_none() -> None:
    h = History()
    corrected = WALL + timedelta(days=1)
    h.add(
        ClaimKind.CAPTURE_CORRECTED, CaptureCorrected(taken_local=corrected, location_source='user')
    )
    row = fold_photo(CAPTURE, h.claims, location_policy='store')
    assert (row.taken_local, row.taken_utc, row.time_source) == (
        corrected,
        corrected - timedelta(hours=1),
        'user',
    )
    h.add(
        ClaimKind.CAPTURE_CORRECTED,
        CaptureCorrected(taken_local=corrected, offset_minutes=-300, location_source='user'),
    )
    assert fold_photo(
        CAPTURE, h.claims, location_policy='store'
    ).taken_utc == corrected + timedelta(hours=5)
    assert (
        fold_photo(None, h.claims[:1], location_policy='store').taken_utc is None
    )  # no offset known anywhere


def test_time_and_position_are_corrected_apart_and_a_position_keeps_its_source() -> None:
    h = History()
    h.add(ClaimKind.CAPTURE_CORRECTED, CaptureCorrected(lat=1.0, lon=2.0, location_source='gpx'))
    h.add(ClaimKind.CAPTURE_CORRECTED, CaptureCorrected(taken_local=WALL, location_source='user'))
    row = fold_photo(CAPTURE, h.claims, location_policy='store')
    assert (row.lat, row.lon, row.location_source) == (1.0, 2.0, 'gpx')
    assert row.time_source == 'user'


def test_title_and_caption_are_set_apart_and_an_empty_string_clears_the_file_value() -> None:
    h = History()
    h.add(ClaimKind.TEXT_SET, TextSet(title='Beach'))
    h.add(ClaimKind.TEXT_SET, TextSet(caption=''))
    row = fold_photo(CAPTURE, h.claims, location_policy='store')
    assert (row.title, row.caption) == ('Beach', None)


@pytest.mark.parametrize(
    'history',
    [
        [],
        [('add', ClaimKind.FAVOURITE_SET, {'value': True})],
        [('add', ClaimKind.TRASHED, {}), ('withdraw', 1, None), ('add', ClaimKind.TRASHED, {})],
    ],
)
def test_revision_counts_every_claim_and_withdraw_of_the_photo(history: list[Any]) -> None:
    h = History()
    for step, what, payload in history:
        if step == 'add':
            model = FlagSet if what is ClaimKind.FAVOURITE_SET else Empty
            h.add(what, model.model_validate(payload))
        else:
            h.withdraw(what)
    assert fold_photo(None, h.claims, location_policy='store').revision == len(history)


@pytest.mark.parametrize(
    ('facts', 'marked'),
    [
        (PhotoFileFacts('IMG_0001.jpg', 4000, 3000, 'Canon', 'EOS', None), False),
        (PhotoFileFacts('/pics/Screenshot 2024-01-01.png', 4000, 3000), True),
        (PhotoFileFacts('IMG_0002.jpg', 4000, 3000, 'Canon', 'EOS', 'Snagit 2024'), True),
        (PhotoFileFacts('a.png', 4000, 3000), True),
        (PhotoFileFacts('a.png', 4000, 3000, 'Canon', None, None), False),
        (PhotoFileFacts('IMG_0003.jpg', 1170, 2532), True),
    ],
)
def test_the_metadata_utility_verdict_is_stored_from_the_facts_of_the_file(
    facts: PhotoFileFacts, marked: bool
) -> None:
    assert fold_photo(CAPTURE, [], facts, location_policy='store').utility_by_metadata is marked


def test_with_no_facts_of_the_file_no_photo_is_a_utility_photo() -> None:
    assert fold_photo(CAPTURE, [], location_policy='store').utility_by_metadata is False


def test_a_photo_folds_as_a_photo_and_a_registered_video_keeps_its_media_kind() -> None:
    """``media_kind`` is the photo's own (``photos.media_kind``): the fold carries it from the file facts, no
    claim changes it, and folding again (a rebuild of ``photo_state``) gives the same value."""
    assert fold_photo(CAPTURE, [], location_policy='store').media_kind == 'photo'
    video = PhotoFileFacts('clip.mp4', 1920, 1080, 'Canon', 'EOS', None, 'video')
    folded = fold_photo(CAPTURE, [], video, location_policy='store')
    assert folded.media_kind == 'video'
    h = History()
    h.add(ClaimKind.FAVOURITE_SET, FlagSet(value=True))
    with_claims = fold_photo(CAPTURE, h.claims, video, location_policy='store')
    assert with_claims.media_kind == 'video'
    assert with_claims.favourite is True
    assert (
        fold_photo(CAPTURE, h.claims, video, location_policy='store') == with_claims
    )  # a rebuild reproduces it


def test_the_metadata_utility_rule_ignores_the_media_kind_of_the_facts() -> None:
    still = PhotoFileFacts('a.png', 4000, 3000)
    as_video = PhotoFileFacts('a.png', 4000, 3000, media_kind='video')
    assert fold_photo(CAPTURE, [], still, location_policy='store').utility_by_metadata is True
    assert fold_photo(CAPTURE, [], as_video, location_policy='store').utility_by_metadata is True
