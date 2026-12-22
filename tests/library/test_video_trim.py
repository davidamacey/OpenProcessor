"""A person's trim of a video (``services/library/video/trims.py``, the ``video_trim`` fold, the detail's ``trim``).

The trim is a claim: the newest live one folds to ``photo_state.trim`` with its revision, taking it off withdraws
every live one, the range rule refuses a part outside the video or under a second, and a stale edit is a 409. The
database half (the locks, the refold, the plan of the read) is the wave run.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from _video_fakes import IMAGE_ID, World, install, video_row

from src.core.exceptions import RequestRejectedError
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_builders_library_advanced import video_trim_set
from src.domain.claims import Claim, commit
from src.domain.fold_gallery_state import PhotoFileFacts
from src.domain.fold_photo import fold_photo, trim_revision
from src.schemas.curation.library_video_analysis import VideoTrimEdit
from src.services.library.video import trims
from src.services.library.video.detail import read_video_detail
from src.services.record.human import RevisionConflictError
from tests._fake_args import fake_gallery_seen, fake_session


PROJECT = uuid.uuid4()
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000bb'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)
VIDEO_FILE = PhotoFileFacts('a.mov', 1920, 1080, media_kind='video')


class Log:
    """A video's claims in the order they were made."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []

    def trim(self, start_s: float, end_s: float) -> int:
        n = len(self.claims) + 1
        draft = video_trim_set(5, start_s=start_s, end_s=end_s, op_id=OP)
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))
        return n

    def withdraw(self, claim_id: int) -> None:
        n = len(self.claims) + 1
        draft = withdraw_claim(claim_id, op_id=OP)
        self.claims.append(commit(draft, claim_id=n, at=T0 + timedelta(minutes=n)))


# --- the range rule ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('start_s', 'end_s', 'duration_s', 'refused'),
    [
        (3.0, 18.5, 100.0, False),
        (0.0, 100.0, 100.0, False),  # the whole video
        (0.0, 100.004, 100.0, False),  # the rounding of the stored real
        (3.0, 100.5, 100.0, True),  # ends after the video
        (-1.0, 5.0, 100.0, True),  # starts before it
        (10.0, 10.9, 100.0, True),  # under a second
        (10.0, 11.0, 100.0, False),  # exactly a second
        (0.0, 5.0, None, True),  # a video with no known length cannot be checked: refused
        (0.0, 5.0, 0.0, True),
    ],
)
def test_a_trim_must_lie_inside_the_video_and_keep_a_second(
    start_s: float, end_s: float, duration_s: float | None, refused: bool
) -> None:
    assert trims.range_refused(start_s, end_s, duration_s) is refused


# --- the fold ----------------------------------------------------------------------------------


def test_a_video_with_no_trim_claim_folds_to_no_trim() -> None:
    assert fold_photo(None, [], VIDEO_FILE, location_policy='store').trim is None


def test_the_newest_live_trim_wins_and_carries_its_revision() -> None:
    log = Log()
    log.trim(3.0, 18.5)
    log.trim(5.0, 20.0)
    assert fold_photo(None, log.claims, VIDEO_FILE, location_policy='store').trim == {
        'start_s': 5.0,
        'end_s': 20.0,
        'revision': 2,
    }


def test_withdrawing_the_newest_trim_brings_the_older_span_back_and_the_revision_still_grows() -> (
    None
):
    log = Log()
    log.trim(3.0, 18.5)
    second = log.trim(5.0, 20.0)
    log.withdraw(second)
    assert fold_photo(None, log.claims, VIDEO_FILE, location_policy='store').trim == {
        'start_s': 3.0,
        'end_s': 18.5,
        'revision': 3,
    }


def test_with_every_trim_withdrawn_there_is_no_trim_and_the_revision_is_zero() -> None:
    log = Log()
    log.withdraw(log.trim(3.0, 18.5))
    assert fold_photo(None, log.claims, VIDEO_FILE, location_policy='store').trim is None
    assert trim_revision(log.claims) == 0


# --- the edit ----------------------------------------------------------------------------------


def _edit(expected: int = 0, start_s: float = 3.0, end_s: float = 18.5) -> VideoTrimEdit:
    return VideoTrimEdit(start_s=start_s, end_s=end_s, expected_revision=expected)


class Writes:
    """What ``set_trim`` and ``clear_trim`` asked of the claim writers."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.applied: list[Any] = []
        self.claims: list[Claim] = []
        self.video: dict[str, Any] | None = video_row(duration_s=100.0)


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> Writes:
    seen = Writes()

    async def video(_project: Any, _image_id: Any) -> Any:
        return seen.video

    async def run_gallery_one(_project: Any, **kwargs: Any) -> Any:
        seen.runs.append(kwargs)
        build = await kwargs['build_for'](None, OP)
        drafts = build(None)
        seen.applied.append(drafts)
        return type('Done', (), {'status': 'written', 'op_id': uuid.uuid4()})()

    async def lock_photos(_session: Any, _keys: Any) -> list[int]:
        return []

    async def load_photo_claims(_session: Any, keys: Any) -> dict[int, list[Claim]]:
        return dict.fromkeys(keys, seen.claims)

    monkeypatch.setattr(trims, '_video', video)
    monkeypatch.setattr(trims, 'run_gallery_one', run_gallery_one)
    monkeypatch.setattr(trims.photo_locks, 'lock_photos', lock_photos)
    monkeypatch.setattr(trims.claims_repo, 'load_photo_claims', load_photo_claims)
    return seen


@pytest.mark.asyncio
async def test_a_trim_outside_the_video_is_refused_before_anything_is_written(
    writes: Writes,
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await trims.set_trim(PROJECT, IMAGE_ID, _edit(end_s=100.5))
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'video_trim_range'
    assert writes.runs == []


@pytest.mark.asyncio
async def test_a_trim_under_a_second_is_refused(writes: Writes) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await trims.set_trim(PROJECT, IMAGE_ID, _edit(start_s=4.0, end_s=4.5))
    assert refused.value.detail['error'] == 'video_trim_range'
    assert writes.runs == []


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_show_is_not_found(writes: Writes) -> None:
    writes.video = None
    assert await trims.set_trim(PROJECT, IMAGE_ID, _edit()) is False
    assert await trims.clear_trim(PROJECT, IMAGE_ID) is False
    assert writes.runs == []


@pytest.mark.asyncio
async def test_the_first_trim_names_revision_zero_and_writes_one_trim_claim_of_the_span(
    writes: Writes,
) -> None:
    assert await trims.set_trim(PROJECT, IMAGE_ID, _edit(expected=0)) is True
    (run,) = writes.runs
    assert run['kind'] == 'video_trim'
    assert run['subjects'].photo_keys == (501,)
    (draft,) = writes.applied[0]
    assert (draft.kind.value, draft.payload.start_s, draft.payload.end_s) == (
        'video_trim',
        3.0,
        18.5,
    )
    assert draft.subject.photo_key == 501


@pytest.mark.asyncio
async def test_an_edit_against_an_older_revision_is_a_409_that_names_the_current_one(
    writes: Writes,
) -> None:
    log = Log()
    log.trim(1.0, 9.0)
    writes.claims = log.claims
    with pytest.raises(RequestRejectedError) as refused:
        await trims.set_trim(PROJECT, IMAGE_ID, _edit(expected=0))
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'revision_conflict'
    assert refused.value.detail['current_revision'] == 1


@pytest.mark.asyncio
async def test_the_builder_raises_the_conflict_the_act_maps(writes: Writes) -> None:
    writes.claims = []
    build = await trims._set_builder(501, _edit(expected=3))(fake_session(), OP)
    with pytest.raises(RevisionConflictError) as conflict:
        build(fake_gallery_seen())
    assert (conflict.value.expected, conflict.value.actual) == (3, 0)


@pytest.mark.asyncio
async def test_taking_the_trim_off_withdraws_every_live_trim_and_refolds_the_photo(
    writes: Writes, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = Log()
    first = log.trim(1.0, 9.0)
    log.trim(2.0, 8.0)
    third = log.trim(3.0, 7.0)
    log.withdraw(third)
    writes.claims = log.claims
    applied: list[dict[str, Any]] = []

    async def apply_gallery(_session: Any, _project: Any, **kwargs: Any) -> None:
        applied.append(kwargs)

    class _Tx:
        async def __aenter__(self) -> Any:
            return object()

        async def __aexit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(trims, 'apply_gallery', apply_gallery)
    monkeypatch.setattr(trims, 'async_session_factory', lambda: lambda: _Tx())
    monkeypatch.setattr(trims, 'project_tx', lambda _s, _p: _Tx())
    assert await trims.clear_trim(PROJECT, IMAGE_ID) is True
    (call,) = applied
    assert sorted(d.withdraws_claim_id for d in call['claims']) == [first, 2]
    assert call['scope'].photos == (501,)


@pytest.mark.asyncio
async def test_taking_off_a_trim_that_is_not_there_writes_nothing(
    writes: Writes, monkeypatch: pytest.MonkeyPatch
) -> None:
    applied: list[Any] = []

    async def apply_gallery(*_a: Any, **_k: Any) -> None:
        applied.append(1)

    class _Tx:
        async def __aenter__(self) -> Any:
            return object()

        async def __aexit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(trims, 'apply_gallery', apply_gallery)
    monkeypatch.setattr(trims, 'async_session_factory', lambda: lambda: _Tx())
    monkeypatch.setattr(trims, 'project_tx', lambda _s, _p: _Tx())
    assert await trims.clear_trim(PROJECT, IMAGE_ID) is True
    assert applied == []


# --- the page ----------------------------------------------------------------------------------


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, bound_library: Any) -> World:
    return install(monkeypatch, World())


@pytest.mark.asyncio
async def test_the_detail_serves_the_trim_with_its_revision_and_its_words(world: World) -> None:
    bare = await read_video_detail(fake_session(), PROJECT, IMAGE_ID, transcode_on=True)
    assert bare is not None
    assert bare.trim is None
    world.trim = {'start_s': 3.0, 'end_s': 18.0, 'revision': 2}
    got = await read_video_detail(fake_session(), PROJECT, IMAGE_ID, transcode_on=True)
    assert got is not None
    assert got.trim is not None
    assert (got.trim.start_s, got.trim.end_s, got.trim.revision) == (3.0, 18.0, 2)
    assert got.trim.words == 'Keeps 0:03 to 0:18.'
