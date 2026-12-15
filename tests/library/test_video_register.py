"""A video becomes a library item: one photo row, its state, its facts and its pending ledger rows.

The first group is offline: the writers ``register_videos`` calls are replaced by recorders, so the order of the
calls and what each is given are proved without a database. The ``db`` group runs the real writers against
PostgreSQL 18 (pending the wave run).
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest
from _video_fakes import MOTION_FACTS

from src.db.repos.library_files import VideoAt
from src.db.repos.library_videos import NewVideo
from src.domain.capture_metadata import CaptureMetadata
from src.domain.content_ref import ContentRef
from src.services.curation.ingest_index import PhotoStore
from src.services.library.metadata import bundles
from src.services.library.video import register
from src.services.library.video.register import (
    VideoToRegister,
    displayed_size,
    new_photo,
    register_videos,
)
from tests._fake_args import fake_arg


if TYPE_CHECKING:
    from src.db.repos.photos import NewPhoto

KEY = 'source/media/trip/clip.mp4'
IMOHASH = 'ab' * 16
SHA = 'cd' * 32


def _row(key: str = KEY, **kw: Any) -> NewVideo:
    base: dict[str, Any] = {
        'content_key': key, 'path': key, 'size_bytes': 4096, 'duration_s': 12.5, 'codec': 'avc1',
        'width': 1920, 'height': 1080, 'capture': None, 'has_track': False, 'start_utc': None,
        'end_utc': None, 'container': 'mov', 'codec_string': 'avc1.640028', 'audio_codec': None,
        'bit_depth': 8, 'transfer': None, 'frame_rate': 30.0, 'rotation_deg': 0,
        'start_offset_s': None, 'tracks_reader': 'v1',
    }  # fmt: skip
    return NewVideo(**{**base, **kw})


def _video(key: str = KEY, imohash: str = IMOHASH, **kw: Any) -> VideoToRegister:
    return VideoToRegister(
        key=key,
        identifier=f'/media/{key}',
        row=_row(key, **kw),
        capture=CaptureMetadata(exif_status='ok'),
        content=ContentRef(size=4096, imohash=imohash, sha256=SHA),
    )


def test_the_displayed_size_swaps_a_quarter_turn() -> None:
    assert displayed_size(_row(rotation_deg=90)) == (1080, 1920)
    assert displayed_size(_row(rotation_deg=0)) == (1920, 1080)


@pytest.mark.parametrize('facts', [{'width': None}, {'height': None}, {'width': 0}])
def test_a_video_with_no_size_has_no_displayed_size(facts: dict[str, Any]) -> None:
    assert displayed_size(_row(**facts)) is None


def test_the_photo_row_of_a_video_is_a_video_of_one_frame_on_the_video_route() -> None:
    photo = new_photo(_video(rotation_deg=90), (1080, 1920), 'media_scan')

    assert photo.media_kind == 'video'
    assert (photo.width, photo.height, photo.frame) == (1080, 1920, 1)
    assert photo.decode_route == 'video_gpu'
    assert photo.storage_key == KEY
    assert photo.imohash == bytes.fromhex(IMOHASH)
    assert photo.content_sha256 == bytes.fromhex(SHA)
    assert photo.source == 'media_scan'


class _Calls:
    """Recorders for the writers; ``duplicate`` names an image id the project already holds."""

    def __init__(self, duplicate: dict[str, str] | None = None) -> None:
        self.events: list[str] = []
        self.photos: list[NewPhoto] = []
        self.capture: list[dict[str, Any]] = []
        self.facts: list[tuple[int, NewVideo]] = []
        self.ledger: list[Any] = []
        self.duplicate = duplicate or {}

    async def store_new_photos(self, _s: Any, _p: Any, _k: int, rows: list[NewPhoto]) -> PhotoStore:
        self.events.append('photos')
        self.photos = list(rows)
        stored = {
            r.image_id: 100 + i for i, r in enumerate(rows) if r.image_id not in self.duplicate
        }
        return PhotoStore(
            stored=stored, duplicate=dict(self.duplicate), taken=set(), raced=set(), lost=set(),
            unframed=set(),
        )  # fmt: skip

    async def store_states(self, _s: Any, _p: Any, *, capture: list[dict[str, Any]]) -> None:
        self.events.append('state')
        self.capture = capture

    async def upsert_videos(
        self, _s: Any, _p: Any, videos: list[tuple[int, NewVideo]]
    ) -> dict[str, int]:
        self.events.append('facts')
        self.facts = videos
        return {v.content_key: 7 for _k, v in videos}

    async def record_ledger(self, _s: Any, _p: Any, entries: list[Any]) -> int:
        self.events.append('ledger')
        self.ledger = entries
        return len(entries)

    async def analyser(self, _s: Any, **_kw: Any) -> int:
        return 3


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    c = _Calls()
    monkeypatch.setattr(register, 'store_new_photos', c.store_new_photos)
    monkeypatch.setattr(register, 'store_states', c.store_states)
    monkeypatch.setattr(register, 'upsert_videos', c.upsert_videos)
    monkeypatch.setattr(register, 'record_ledger', c.record_ledger)
    monkeypatch.setattr(register, 'get_or_create_analyser', c.analyser)
    monkeypatch.setattr(register, 'capture_analyser', lambda _s: c.analyser(_s))
    return c


async def _register(videos: list[VideoToRegister]) -> list[register.Registered]:
    return await register_videos(
        fake_arg(None), fake_arg(None), 1, videos, source='media_scan', policy='store'
    )


@pytest.mark.asyncio
async def test_a_video_is_stored_through_the_one_photo_writer_then_its_state_facts_and_ledger(
    calls: _Calls,
) -> None:
    [answer] = await _register([_video()])

    assert calls.events == ['photos', 'state', 'facts', 'ledger']
    assert answer.outcome == 'registered'
    assert (answer.photo_key, answer.video_key) == (100, 7)
    assert answer.image_id == calls.photos[0].image_id
    assert [photo_key for photo_key, _row_ in calls.facts] == [100]
    assert [r['photo_key'] for r in calls.capture] == [100]


@pytest.mark.asyncio
async def test_the_analysis_ledger_row_is_pending_and_the_capture_row_done(calls: _Calls) -> None:
    await _register([_video()])

    by_kind = {e.kind: e.state for e in calls.ledger}
    assert by_kind == {'capture_parser': 'done', 'video_analysis': 'pending'}
    assert {e.photo_key for e in calls.ledger} == {100}


@pytest.mark.asyncio
async def test_a_video_with_no_size_is_refused_and_stores_nothing(calls: _Calls) -> None:
    [answer] = await _register([_video(width=None)])

    assert (answer.outcome, answer.reason) == ('refused', 'video_unreadable')
    assert calls.photos == []
    assert calls.facts == []


@pytest.mark.asyncio
async def test_a_duplicate_answers_the_held_image_and_writes_no_facts(calls: _Calls) -> None:
    held = new_photo(_video(), (1920, 1080), 'media_scan').image_id
    calls.duplicate = {held: 'f' * 32}

    [answer] = await _register([_video()])

    assert (answer.outcome, answer.image_id) == ('duplicate', 'f' * 32)
    assert calls.facts == []
    assert [e for e in calls.ledger if e.kind == 'video_analysis'] == []


@pytest.mark.asyncio
async def test_a_second_copy_of_a_video_in_one_call_is_a_duplicate_of_the_first(
    calls: _Calls,
) -> None:
    """Two files with the same bytes in one chunk (a copy in the same day folder) are one photo: the
    second gets no facts row, which ``uq_library_videos_photo`` would refuse and fail the whole scan."""
    answers = await _register([_video('source/a.mp4'), _video('source/copy_of_a.mp4')])

    first, second = answers
    assert first.outcome == 'registered'
    assert (second.outcome, second.image_id) == ('duplicate', first.image_id)
    assert [v.content_key for _photo, v in calls.facts] == ['source/a.mp4']
    assert {e.photo_key for e in calls.ledger} == {100}
    assert len(calls.capture) == 1


@pytest.mark.asyncio
async def test_a_second_video_with_the_same_imohash_but_other_bytes_is_not_stored(
    calls: _Calls,
) -> None:
    other = dataclasses.replace(
        _video('source/b.mp4'), content=ContentRef(size=4096, imohash=IMOHASH, sha256='ef' * 32)
    )

    first, second = await _register([_video('source/a.mp4'), other])

    assert (first.outcome, second.outcome) == ('registered', 'failed')
    assert [v.content_key for _photo, v in calls.facts] == ['source/a.mp4']


@pytest.mark.asyncio
async def test_each_video_of_a_call_gets_its_own_answer_in_order(calls: _Calls) -> None:
    videos = [
        _video('source/a.mp4', 'aa' * 16),
        _video('source/b.mp4', 'bb' * 16, height=None),
        _video('source/c.mp4', 'cc' * 16),
    ]

    answers = await _register(videos)

    assert [(a.key, a.outcome) for a in answers] == [
        ('source/a.mp4', 'registered'),
        ('source/b.mp4', 'refused'),
        ('source/c.mp4', 'registered'),
    ]
    assert [p.media_kind for p in calls.photos] == ['video', 'video']
    assert dataclasses.is_dataclass(answers[0])


# --- a clip registered before its still arrives ------------------------------------------------


class _Pairing:
    """Recorders for what ``adopt_clips`` reads and writes."""

    def __init__(self, clip_taken: str) -> None:
        self.events: list[str] = []
        self.members: list[Any] = []
        self.clips: list[Any] = []
        self.clip_taken = clip_taken

    async def videos_by_content_key(self, _s: Any, _p: Any, keys: list[str]) -> list[Any]:
        return [
            VideoAt(
                photo_key=55,
                content_key=k,
                size_bytes=900,
                capture={'taken_local': self.clip_taken},
                facts=MOTION_FACTS,
                tracks_reader='3',
            )
            for k in keys
            if k == 'source/trip/IMG_1.mov'
        ]

    async def taken_local_of(self, _s: Any, keys: list[int]) -> dict[int, Any]:
        return {k: datetime.fromisoformat('2023-10-10T14:00:01') for k in keys}

    async def record_photo_files(self, _s: Any, _p: Any, _k: int, rows: list[Any]) -> None:
        self.events.append('member')
        self.members = rows

    async def upsert_motion_clips(self, _s: Any, _p: Any, rows: list[Any]) -> None:
        self.clips = rows


@pytest.fixture
def pairing(monkeypatch: pytest.MonkeyPatch) -> _Pairing:
    p = _Pairing('2023-10-10T14:00:02')
    monkeypatch.setattr(bundles, 'videos_by_content_key', p.videos_by_content_key)
    monkeypatch.setattr(bundles, 'taken_local_of', p.taken_local_of)
    monkeypatch.setattr(bundles, 'record_photo_files', p.record_photo_files)
    monkeypatch.setattr(bundles, 'upsert_motion_clips', p.upsert_motion_clips)
    return p


@pytest.mark.asyncio
async def test_a_registered_clip_becomes_the_member_of_its_still_and_is_handed_back_as_an_item(
    pairing: _Pairing,
) -> None:
    got = await bundles.adopt_clips(
        fake_arg(None), fake_arg(None), 1, [(7, 'source/trip/IMG_1.heic')]
    )

    assert (got.clips, got.registered) == (1, (55,))
    assert [(m.photo_key, m.role, m.storage_key, m.size_bytes) for m in pairing.members] == [
        (7, 'motion', 'source/trip/IMG_1.mov', 900)
    ], 'the member row names the clip file and its size, so the scan holds it back'
    assert [(c.photo_key, c.storage_key, c.tracks_reader, c.facts) for c in pairing.clips] == [
        (7, 'source/trip/IMG_1.mov', '3', MOTION_FACTS)
    ], 'the adopted clip keeps the facts its video row held'


@pytest.mark.asyncio
async def test_a_clip_whose_time_does_not_match_stays_an_item(pairing: _Pairing) -> None:
    pairing.clip_taken = '2023-10-10T15:00:00'

    got = await bundles.adopt_clips(
        fake_arg(None), fake_arg(None), 1, [(7, 'source/trip/IMG_1.heic')]
    )

    assert (got.clips, got.registered) == (0, ())
    assert pairing.members == []
