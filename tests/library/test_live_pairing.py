"""A Live Photo's clip is matched to its still by Apple's content identifier, not only by the file stem.

Offline: the reads and the writer the link functions call are replaced by recorders, so the rule is
tested on its own. The identifier is ``ContentIdentifier`` of the still's Apple maker note and of the
clip's ``Keys`` atom (``src/domain/capture_metadata.py``); the database columns are
``photo_capture.content_identifier`` and ``library_videos.capture``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest
from _video_fakes import MOTION_FACTS

from src.db.repos.library_files import StoredAtKey, VideoAt
from src.services.library.metadata import bundles
from src.services.library.metadata.bundles import (
    MemberFile,
    adopt_clips,
    confirms_pair,
    link_members,
)
from tests._fake_args import fake_arg


STILL = 'source/trip/IMG_1.HEIC'
CLIP = 'source/trip/IMG_1.MOV'
TAKEN = datetime.fromisoformat('2023-10-10T14:00:00')


def _stored(photo_key: int, state: str = 'present') -> StoredAtKey:
    return StoredAtKey(
        photo_key,
        f'{photo_key:032x}',
        b'\x01' * 32,
        None,
        state,
        'photo',
        640,
        480,
        1,
        TAKEN,
    )


@pytest.mark.parametrize(
    ('member_id', 'still_id', 'member_taken', 'paired'),
    [
        ('A-1', 'A-1', '2023-10-10T14:00:01', True),
        ('A-1', 'B-2', '2023-10-10T14:00:01', False),
        (
            'A-1',
            'A-1',
            '2023-10-10T18:00:00',
            True,
        ),  # the identifier decides, whatever the clocks say
        ('A-1', None, '2023-10-10T14:00:01', True),
        ('A-1', None, '2023-10-10T18:00:00', False),
        (None, 'A-1', '2023-10-10T14:00:01', True),
        (
            None,
            None,
            '2023-10-10T14:00:01',
            True,
        ),  # no identifier anywhere: today's stem and time rule
        (None, None, '2023-10-10T18:00:00', False),
        (None, None, None, False),
    ],
)
def test_two_identifiers_decide_the_pair_and_otherwise_the_capture_time_does(
    member_id: str | None, still_id: str | None, member_taken: str, paired: bool
) -> None:
    assert confirms_pair(member_id, still_id, member_taken, TAKEN) is paired


class _Reads:
    """What ``link_members`` and ``adopt_clips`` read and write, kept in memory."""

    def __init__(self, still_id: str | None, clip_id: str | None, clip_taken: str) -> None:
        self.still_id, self.clip_id, self.clip_taken = still_id, clip_id, clip_taken
        self.members: list[Any] = []
        self.clips: list[Any] = []
        self.id_reads = 0
        self.at_key: dict[str, list[StoredAtKey]] = {STILL: [_stored(7)]}

    async def stored_at_keys(
        self, _s: Any, _p: Any, keys: list[str]
    ) -> dict[str, list[StoredAtKey]]:
        return {k: rows for k, rows in self.at_key.items() if k in keys}

    async def taken_local_of(self, _s: Any, keys: list[int]) -> dict[int, datetime]:
        return dict.fromkeys(keys, TAKEN)

    async def content_identifiers_of(self, _s: Any, keys: list[int]) -> dict[int, str]:
        self.id_reads += 1
        return {} if self.still_id is None else dict.fromkeys(keys, self.still_id)

    async def record_photo_files(self, _s: Any, _p: Any, _k: int, rows: list[Any]) -> None:
        self.members = rows

    async def upsert_motion_clips(self, _s: Any, _p: Any, rows: list[Any]) -> None:
        self.clips = rows

    async def videos_by_content_key(self, _s: Any, _p: Any, keys: list[str]) -> list[VideoAt]:
        capture: dict[str, Any] = {'taken_local': self.clip_taken}
        if self.clip_id is not None:
            capture['content_identifier'] = self.clip_id
        return [VideoAt(55, k, 900, capture, MOTION_FACTS, '3') for k in keys if k == CLIP]

    async def nothing(self, *_args: Any) -> None:
        return None


def _reads(
    monkeypatch: pytest.MonkeyPatch,
    still_id: str | None,
    clip_id: str | None,
    clip_taken: str = '2023-10-10T14:00:01',
) -> _Reads:
    r = _Reads(still_id, clip_id, clip_taken)
    for name in (
        'stored_at_keys',
        'taken_local_of',
        'content_identifiers_of',
        'record_photo_files',
        'upsert_motion_clips',
        'videos_by_content_key',
    ):
        monkeypatch.setattr(bundles, name, getattr(r, name))
    monkeypatch.setattr(bundles, 'insert_orphans', r.nothing)
    monkeypatch.setattr(bundles, 'delete_orphans', r.nothing)
    return r


def _clip(identifier: str | None, taken: str = '2023-10-10T14:00:01') -> MemberFile:
    return MemberFile(
        'motion',
        CLIP,
        900,
        taken,
        content_identifier=identifier,
        facts=MOTION_FACTS,
        tracks_reader='3',
    )


@pytest.mark.asyncio
async def test_a_clip_and_a_still_of_one_stem_with_different_identifiers_are_not_paired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='B-2')

    done = await link_members(fake_arg(None), fake_arg(None), 1, [_clip('B-2')])

    assert (done.linked, done.plain) == ({}, [CLIP]), 'the clip stays a video of its own'
    assert reads.members == []


@pytest.mark.asyncio
async def test_a_clip_and_a_still_with_the_same_identifier_are_paired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='A-1')

    done = await link_members(
        fake_arg(None), fake_arg(None), 1, [_clip('A-1', taken='2023-10-10T18:00:00')]
    )

    assert done.linked == {CLIP: 7}
    assert [(m.photo_key, m.role, m.storage_key) for m in reads.members] == [(7, 'motion', CLIP)]
    assert [(c.photo_key, c.storage_key, c.facts) for c in reads.clips] == [(7, CLIP, MOTION_FACTS)]


@pytest.mark.asyncio
async def test_a_pair_with_no_identifier_keeps_the_stem_and_time_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id=None, clip_id=None)

    near = await link_members(fake_arg(None), fake_arg(None), 1, [_clip(None)])
    far = await link_members(
        fake_arg(None), fake_arg(None), 1, [_clip(None, taken='2023-10-10T15:00:00')]
    )

    assert (near.linked, far.plain) == ({CLIP: 7}, [CLIP])
    assert reads.id_reads == 0, 'no clip carries an identifier, so no identifier is read'


@pytest.mark.asyncio
async def test_a_registered_clip_with_another_identifier_stays_an_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='B-2')

    got = await adopt_clips(fake_arg(None), fake_arg(None), 1, [(7, STILL)])

    assert (got.clips, got.registered) == (0, ())
    assert reads.members == []


@pytest.mark.asyncio
async def test_a_registered_clip_with_the_same_identifier_becomes_the_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='A-1')

    got = await adopt_clips(fake_arg(None), fake_arg(None), 1, [(7, STILL)])

    assert (got.clips, got.registered) == (1, (55,))
    assert [(m.photo_key, m.storage_key) for m in reads.members] == [(7, CLIP)]
    assert [(c.photo_key, c.facts, c.tracks_reader) for c in reads.clips] == [
        (7, MOTION_FACTS, '3')
    ]


@pytest.mark.asyncio
async def test_a_motion_member_with_no_stream_facts_is_refused_never_recorded_bare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='A-1')
    bare = MemberFile('motion', CLIP, 900, '2023-10-10T14:00:01', content_identifier='A-1')

    with pytest.raises(ValueError, match='no stream facts'):
        await link_members(fake_arg(None), fake_arg(None), 1, [bare])

    assert (reads.members, reads.clips) == ([], [])


@pytest.mark.asyncio
async def test_a_clip_with_a_reader_no_row_vouches_for_is_not_adopted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='A-1')

    async def unstamped(_s: Any, _p: Any, keys: list[str]) -> list[VideoAt]:
        return [
            VideoAt(55, k, 900, {'content_identifier': 'A-1'}, MOTION_FACTS, None) for k in keys
        ]

    monkeypatch.setattr(bundles, 'videos_by_content_key', unstamped)

    got = await adopt_clips(fake_arg(None), fake_arg(None), 1, [(7, STILL)])

    assert (got.clips, reads.clips) == (0, [])


@pytest.mark.asyncio
async def test_the_lowest_present_photo_at_the_key_takes_the_member_and_a_missing_one_never_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='A-1')
    reads.at_key = {STILL: [_stored(3, 'missing'), _stored(9), _stored(7)]}

    done = await link_members(fake_arg(None), fake_arg(None), 1, [_clip('A-1')])

    assert done.linked == {CLIP: 7}
    assert [(m.photo_key, m.storage_key) for m in reads.members] == [(7, CLIP)]


@pytest.mark.asyncio
async def test_a_key_held_only_by_a_missing_photo_links_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, still_id='A-1', clip_id='A-1')
    reads.at_key = {STILL: [_stored(3, 'missing')]}

    done = await link_members(fake_arg(None), fake_arg(None), 1, [_clip('A-1')])

    assert (done.linked, done.plain) == ({}, [CLIP])
    assert reads.members == []
