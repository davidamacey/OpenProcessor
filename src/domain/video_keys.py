"""Store keys of a prepared video version: one folder per (video, mode, attempt).

A version lives at ``store/projects/<project key>/derived/video/<video id>/<mode>-<playable key>``
(kind ``video``, written only by the media workers). ``playable_key`` is an identity value never
reused, so a late writer of an old attempt never touches a newer folder. Every key is built with
:func:`src.domain.storage_keys.store_kind_key`, so the writable-kind rule applies to it.
"""

from __future__ import annotations

import re
import uuid

from src.domain.storage_keys import make_key, parse_key, store_kind_key
from src.domain.wire_ids import to_wire


VIDEO_KIND = 'video'
#: The two preparations (the ``video_playables.mode`` values and the wire's ``PreparedMode``).
PREPARED_MODES = ('remux', 'transcode')
#: Every mode a folder may hold: the two preparations a person plays, the ``analysis`` copy the video engine reads when
#: NVDEC cannot decode the original (stored, never served) and the ``preview`` a grid tile plays on hover (served by
#: its own route, never chosen for playback).
STORED_MODES = (*PREPARED_MODES, 'analysis', 'preview')
#: The recipe of the ``analysis`` copy (``analysis_copy.analysis_argv``) is part of its file name, so a copy made by an
#: older recipe (the first, unnumbered one wrote ``analysis.mp4``) is never the file a reader finds: it is replaced, once
#: per recipe. Raise it with every change of the copy's argv that changes what the video engine can read.
ANALYSIS_RECIPE = 1
ANALYSIS_NAME = f'analysis-r{ANALYSIS_RECIPE}.mp4'
PREVIEW_NAME = 'preview.mp4'
REMUX_NAME = 'remux.mp4'
#: What a client may ask of an HLS folder; the route checks a name against this before any key is built.
HLS_NAME = re.compile(r'(?:init\.mp4|seg_[0-9]{5}\.m4s|index\.m3u8)')
#: The encoder's own progress playlist: written by the job, never served.
FFMPEG_PLAYLIST = 'ffmpeg.m3u8'
STILLS_FOLDER = 'stills'
STORYBOARD_FOLDER = 'storyboard'


def still_name(t_s: float) -> str:
    """The file of the still taken at ``t_s`` seconds: the time in whole milliseconds, nine digits."""
    return f'{round(t_s * 1000):09d}.jpg'


def videos_root(project_key: int) -> str:
    """``store/projects/<key>/derived/video``: the folders of every video of the project."""
    return store_kind_key(str(project_key), VIDEO_KIND)


def video_folder(project_key: int, image_id: uuid.UUID) -> str:
    """``store/projects/<key>/derived/video/<video id>``: every prepared version of one video.

    Raises:
        TypeError: ``image_id`` is not a ``uuid.UUID``.
    """
    if not isinstance(image_id, uuid.UUID):
        raise TypeError(f'video id must be a uuid.UUID: {image_id!r}')
    return store_kind_key(str(project_key), VIDEO_KIND, to_wire(image_id))


def image_id_of(key: str) -> uuid.UUID | None:
    """The video id a file key under :func:`videos_root` names, or ``None`` for any other key."""
    parts = parse_key(key).parts
    if len(parts) < 5 or parts[3] != VIDEO_KIND:
        return None
    try:
        return uuid.UUID(parts[4])
    except ValueError:
        return None


def playable_folder(project_key: int, image_id: uuid.UUID, mode: str, playable_key: int) -> str:
    """``store/projects/<key>/derived/video/<video id>/<mode>-<playable key>``.

    Raises:
        TypeError: ``image_id`` is not a ``uuid.UUID`` (a wire string never reaches a key unchecked).
        ValueError: ``mode`` is not a prepared mode or ``playable_key`` is below 1.
    """
    if not isinstance(image_id, uuid.UUID):
        raise TypeError(f'video id must be a uuid.UUID: {image_id!r}')
    if mode not in STORED_MODES:
        raise ValueError(f'not a stored video mode: {mode!r}')
    if playable_key < 1:
        raise ValueError(f'playable key must be at least 1: {playable_key}')
    return store_kind_key(str(project_key), VIDEO_KIND, to_wire(image_id), f'{mode}-{playable_key}')


def remux_file(folder: str) -> str:
    """The remuxed MP4 inside a ``remux`` folder."""
    return _in_folder(folder, REMUX_NAME)


def remux_part_file(folder: str) -> str:
    """The file ffmpeg writes a remux to; renamed to :func:`remux_file` when complete."""
    return _in_folder(folder, REMUX_NAME + '.part')


def analysis_file(folder: str) -> str:
    """The progressive H.264 MP4 of the current recipe inside an ``analysis`` folder."""
    return _in_folder(folder, ANALYSIS_NAME)


def preview_file(folder: str) -> str:
    """The silent hover-preview MP4 inside a ``preview`` folder."""
    return _in_folder(folder, PREVIEW_NAME)


def still_file(project_key: int, image_id: uuid.UUID, t_s: float) -> str:
    """``store/projects/<key>/derived/video/<video id>/stills/<ms>.jpg``: the kept still of a sampled frame.

    The folder is under the video's own, so erasing the video removes its stills (L-VI1b's root rule).
    """
    return _in_folder(
        store_kind_key(str(project_key), VIDEO_KIND, to_wire(image_id), STILLS_FOLDER),
        still_name(t_s),
    )


def storyboard_folder(project_key: int, image_id: uuid.UUID) -> str:
    """``store/projects/<key>/derived/video/<video id>/storyboard``: the sheets of one video's scrubbing previews."""
    return store_kind_key(str(project_key), VIDEO_KIND, to_wire(image_id), STORYBOARD_FOLDER)


def storyboard_file(project_key: int, image_id: uuid.UUID, sheet: int) -> str:
    """``store/projects/<key>/derived/video/<video id>/storyboard/<sheet>.jpg``: one sheet of 100 tiles.

    The folder is under the video's own, so erasing the video removes its sheets (L-VI1b's root rule).

    Raises:
        ValueError: ``sheet`` is negative.
    """
    if sheet < 0:
        raise ValueError(f'sheet number must not be negative: {sheet}')
    return _in_folder(storyboard_folder(project_key, image_id), f'{sheet}.jpg')


def hls_file(folder: str, name: str) -> str:
    """A file of a ``transcode`` folder: a servable HLS name or the internal ffmpeg playlist.

    Raises:
        ValueError: ``name`` is neither.
    """
    if name != FFMPEG_PLAYLIST and not HLS_NAME.fullmatch(name):
        raise ValueError(f'not an HLS file name: {name!r}')
    return _in_folder(folder, name)


def _in_folder(folder: str, name: str) -> str:
    parsed = parse_key(folder)
    return make_key(parsed.root, *parsed.parts, name)
