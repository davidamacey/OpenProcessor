"""What a queued act keeps of its drafts when the person decided something since it was asked."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

from src.domain import (
    claim_builders_entity as entity,
    claim_builders_library_meta as meta,
    claim_builders_library_photo as photo,
)
from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
from src.domain.claim_payloads import CaptureCorrected, TextSet
from src.domain.claims import Claim, ClaimDraft, Subject, commit
from src.domain.later_changes import without_changed


WALL_CLOCK = dt.datetime.fromisoformat('2026-01-02T10:00:00')
"""A photo's own wall clock: no time zone."""


def _later(draft: ClaimDraft) -> Claim:
    return commit(draft, claim_id=900, at=dt.datetime(2026, 12, 1, tzinfo=dt.UTC))


def _text(**fields: str) -> ClaimDraft:
    return meta.text_set(1, op_id=None, **fields)


def test_a_later_restore_stops_a_queued_trash_of_that_photo_only() -> None:
    drafts = [photo.trashed(1, op_id=None), photo.trashed(2, op_id=None)]
    kept = without_changed(drafts, [_later(photo.untrashed(1, op_id=None))])
    assert kept == [drafts[1]]


def test_a_later_title_leaves_the_queued_caption() -> None:
    kept = without_changed([_text(title='old', caption='kept')], [_later(_text(title='mine'))])
    assert [d.payload for d in kept] == [TextSet(caption='kept')]
    assert without_changed([_text(title='old')], [_later(_text(title='mine'))]) == []


def test_a_later_place_leaves_the_queued_time() -> None:
    both = CaptureCorrected(taken_local=WALL_CLOCK, lat=1.0, lon=2.0, location_source='user')
    draft = ClaimDraft(
        ActorKind.HUMAN,
        'api',
        None,
        ClaimKind.CAPTURE_CORRECTED,
        Subject(SubjectKind.MEDIA, photo_key=1),
        both,
    )
    place = CaptureCorrected(lat=3.0, lon=4.0, location_source='user')
    kept = without_changed([draft], [_later(replace(draft, payload=place))])
    assert [d.payload for d in kept] == [
        CaptureCorrected(taken_local=WALL_CLOCK, location_source='user')
    ]


def test_a_later_take_out_stops_the_queued_add_to_that_album_only() -> None:
    drafts = [entity.member_added(a, photo_key=1, photo_id='ab' * 16, op_id=None) for a in (3, 4)]
    out = entity.member_removed(3, photo_key=1, photo_id='ab' * 16, op_id=None)
    assert without_changed(drafts, [_later(out)]) == [drafts[1]]
