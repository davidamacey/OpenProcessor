"""``cover_redaction``: what the pictures that stand for a photo carry to be covered, read once for a page."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.schemas.curation.privacy_display import RedactBox
from src.services.privacy import cover_redaction as covers
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.uuid4()
FACE = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])


class World:
    """Stands in for the styles read, the boxes read and the key lookup, and records what was asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, styles: dict[str, str]) -> None:
        self.styles = styles
        self.style_reads = 0
        self.box_reads: list[list[int]] = []
        self.key_reads: list[list[str]] = []
        self.keys = {'a': 1, 'b': 2}
        monkeypatch.setattr(covers, 'surface_styles', self._styles)
        monkeypatch.setattr(covers, 'redact_for_photos', self._boxes)
        monkeypatch.setattr(covers, 'photo_keys_by_image_id', self._keys)

    async def _styles(self, *_a: Any) -> dict[str, str]:
        self.style_reads += 1
        return self.styles

    async def _boxes(
        self, _s: Any, _p: Any, keys: list[int], styles: dict[str, str]
    ) -> dict[int, PhotoRedaction]:
        self.box_reads.append(list(keys))
        if not styles:
            return {k: PhotoRedaction() for k in keys}
        return {k: PhotoRedaction((FACE,), pending=k == 2) for k in keys}

    async def _keys(self, _s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        self.key_reads.append(list(ids))
        return {i: self.keys[i] for i in ids if i in self.keys}


@pytest.mark.asyncio
async def test_a_page_of_covers_is_one_styles_read_and_one_batched_box_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, {'face': 'blur'})
    got = await covers.covers_by_key(None, PROJECT, [3, 1, None, 3, 2])  # type: ignore[arg-type]
    assert (world.style_reads, world.box_reads) == (1, [[1, 2, 3]])
    assert got[1] == PhotoRedaction((FACE,))
    assert got[2].pending


@pytest.mark.asyncio
async def test_a_page_with_no_cover_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(monkeypatch, {'face': 'blur'})
    assert await covers.covers_by_key(None, PROJECT, [None, None]) == {}  # type: ignore[arg-type]
    assert await covers.covers_by_image_id(None, PROJECT, [None]) == {}  # type: ignore[arg-type]
    assert (world.style_reads, world.box_reads, world.key_reads) == (0, [], [])


@pytest.mark.asyncio
async def test_under_show_a_cover_carries_nothing_and_no_key_is_looked_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, {})
    by_id = await covers.covers_by_image_id(None, PROJECT, ['a', 'b'])  # type: ignore[arg-type]
    assert by_id == {'a': PhotoRedaction(), 'b': PhotoRedaction()}
    assert world.key_reads == []
    assert world.box_reads == []


@pytest.mark.asyncio
async def test_covers_named_by_image_id_are_mapped_to_keys_in_one_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, {'plate': 'cover'})
    got = await covers.covers_by_image_id(None, PROJECT, ['b', 'a', 'a'])  # type: ignore[arg-type]
    assert world.key_reads == [['a', 'b']]
    assert len(world.box_reads) == 1
    assert got['a'] == PhotoRedaction((FACE,))
    assert got['b'].pending


@pytest.mark.asyncio
async def test_a_cover_whose_photo_is_not_in_the_library_stays_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    World(monkeypatch, {'face': 'cover'})
    got = await covers.covers_by_image_id(None, PROJECT, ['a', 'gone'])  # type: ignore[arg-type]
    assert got['gone'] == covers.NOT_FOUND
    assert got['gone'].pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('styles', 'expected'),
    [({'face': 'blur'}, True), ({'plate': 'cover'}, False), ({}, False)],
)
async def test_faces_are_covered_only_while_their_action_draws_something(
    monkeypatch: pytest.MonkeyPatch, styles: dict[str, str], expected: bool
) -> None:
    World(monkeypatch, styles)
    assert await covers.faces_covered(None, PROJECT) is expected  # type: ignore[arg-type]


def test_a_card_with_no_cover_has_nothing_to_draw_and_an_unasked_cover_raises() -> None:
    assert covers.cover_of({}, None) == PhotoRedaction()
    with pytest.raises(KeyError):
        covers.cover_of({}, 5)
    assert covers.served(PhotoRedaction((FACE,), pending=True)) == {
        'redact': [FACE],
        'redact_pending': True,
    }


@pytest.mark.asyncio
async def test_covers_of_frames_are_one_styles_read_and_one_batched_frame_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, {'face': 'blur'})
    asked: list[list[tuple[int, float]]] = []

    async def frames(
        _s: Any, _p: Any, wanted: list[tuple[int, float]], _styles: dict[str, str]
    ) -> dict[tuple[int, float], PhotoRedaction]:
        asked.append(list(wanted))
        return {f: PhotoRedaction((FACE,)) for f in wanted}

    monkeypatch.setattr(covers, 'redact_for_frames', frames)
    got = await covers.covers_by_frame(None, PROJECT, [(2, 4.0), (1, 2.0), (2, 4.0)])  # type: ignore[arg-type]
    assert (world.style_reads, asked) == (1, [[(1, 2.0), (2, 4.0)]])
    assert got[(1, 2.0)] == PhotoRedaction((FACE,))
    assert await covers.covers_by_frame(None, PROJECT, []) == {}  # type: ignore[arg-type]
    assert world.style_reads == 1
