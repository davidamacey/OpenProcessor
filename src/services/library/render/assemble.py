"""The inputs of a render's filtergraph from its timeline: the shots with their files and overlays, the
two cards and the music. Pure, apart from drawing the card and caption pictures into a folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.memory_timeline import FULL_FRAME
from src.services.library.render import overlays
from src.services.library.render.crops import shot_box
from src.services.library.render.ffmpeg_graph import (
    PRESET_SIZE,
    CardInput,
    ClipInput,
    MusicInput,
    ShotInput,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from src.domain.memory_timeline import Music, Timeline
    from src.services.library.video.gpu_media import Decode


@dataclass(frozen=True)
class Pictures:
    """The pictures drawn for a render: a card each (``None`` when the timeline has none) and, per
    shot, its caption overlay (``None`` for a shot with neither chapter title nor caption)."""

    title: CardInput | None
    end: CardInput | None
    captions: list[Path | None]


def draw_pictures(folder: Path, timeline: Timeline) -> Pictures:
    """Draw the cards and the caption overlays of ``timeline`` as PNG files in ``folder``."""
    size = PRESET_SIZE[timeline.preset]
    title: CardInput | None = None
    if timeline.title_card is not None:
        card = timeline.title_card
        overlays.title_card(folder / 'title.png', size, card.title, card.subtitle)
        title = CardInput(str(folder / 'title.png'), card.duration_s)
    end: CardInput | None = None
    if timeline.end_card is not None:
        overlays.end_card(folder / 'end.png', size, timeline.end_card.lines)
        end = CardInput(str(folder / 'end.png'), timeline.end_card.duration_s)
    captions: list[Path | None] = []
    for index, shot in enumerate(timeline.items):
        path = folder / f'caption{index}.png'
        drawn = overlays.caption_overlay(path, size, shot.chapter_title, shot.caption)
        captions.append(path if drawn else None)
    return Pictures(title, end, captions)


def shot_inputs(
    timeline: Timeline,
    files: Sequence[Path],
    captions: Sequence[Path | None],
    aspects: Sequence[float],
    decodes: Sequence[Decode | None],
) -> list[ShotInput]:
    """One :class:`ShotInput` per item, from its file, caption overlay and photo aspect. The file of a
    clip shot is the video; the engine cuts nothing for it, so it has no crop and no motion, and ``decodes``
    says how it is decoded (``None`` for a shot that is no clip)."""
    return [
        ShotInput(
            image=str(file),
            start_s=shot.start_s,
            duration_s=shot.duration_s,
            transition=shot.transition,
            transition_s=shot.transition_s,
            from_=shot.motion.from_,
            to=shot.motion.to,
            photo_aspect=aspect,
            crop_box=FULL_FRAME
            if shot.clip is not None
            else shot_box(shot.motion.from_, shot.motion.to, aspect, timeline.preset),
            overlay=None if caption is None else str(caption),
            clip=None
            if shot.clip is None
            else ClipInput(
                shot.clip.start_s,
                shot.clip.end_s,
                shot.clip.with_sound,
                decode=() if decode is None else decode.options,
            ),
        )
        for shot, file, caption, aspect, decode in zip(
            timeline.items, files, captions, aspects, decodes, strict=True
        )
    ]


def music_input(music: Music, path: Path) -> MusicInput:
    """The timeline's music setting with the stored track's file."""
    return MusicInput(
        path=str(path),
        start_s=music.start_s,
        gain_db=music.gain_db,
        fade_in_s=music.fade_in_s,
        fade_out_s=music.fade_out_s,
    )
