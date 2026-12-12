"""The video analysis settings: whether videos are analysed and which engines do it.

``OP_VIDEO_ANALYSE`` is ``on`` (the default) or ``off`` (videos are registered and never analysed,
for a machine without a GPU). ``OP_VIDEO_ENGINE_URLS`` lists the engines' gRPC addresses
(``host:port``, comma separated; one per card). Read once by the caller; a value that cannot be
used refuses the start naming the variable (``EnvError``), so analysis never runs against no engine
or a typo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Self, get_args

from src.config.env import EnvError, env_choice, env_str


AnalyseMode = Literal['on', 'off']

DEFAULT_ANALYSE: AnalyseMode = 'on'
DEFAULT_URLS: tuple[str, ...] = ('video-engine-0:50051',)
#: The object detector a video runs when nothing else is chosen: the same literal as the Rust engine's own default
#: (``DEFAULT_OBJECT_MODEL`` in ``engine/crates/frame_engine/src/video/settings.rs``, pinned equal by a test).
DEFAULT_OBJECT_MODEL = 'yolo26_small_trt'
_ADDRESS = re.compile(r'[A-Za-z0-9][A-Za-z0-9.-]*:[0-9]{1,5}')


@dataclass(frozen=True)
class VideoEngineSettings:
    analyse: AnalyseMode
    urls: tuple[str, ...]

    @classmethod
    def from_env(cls) -> Self:
        """Both variables; with analysis ``off`` no address is read.

        Raises:
            EnvError: ``OP_VIDEO_ANALYSE`` is not ``on`` or ``off``; with analysis on,
                ``OP_VIDEO_ENGINE_URLS`` lists no address, an address that is not ``host:port``,
                or one twice.
        """
        analyse = env_choice('OP_VIDEO_ANALYSE', get_args(AnalyseMode), DEFAULT_ANALYSE)
        if analyse == 'off':
            return cls(analyse=analyse, urls=())
        raw = env_str('OP_VIDEO_ENGINE_URLS', ','.join(DEFAULT_URLS))
        urls = tuple(part for part in (p.strip() for p in raw.split(',')) if part)
        if not urls:
            raise EnvError(
                'OP_VIDEO_ENGINE_URLS',
                raw,
                'lists no engine; give host:port, e.g. video-engine-0:50051',
            )
        for url in urls:
            if not _ADDRESS.fullmatch(url):
                raise EnvError('OP_VIDEO_ENGINE_URLS', raw, f'{url!r} is not host:port')
        if len(set(urls)) != len(urls):
            raise EnvError('OP_VIDEO_ENGINE_URLS', raw, 'lists an engine twice')
        return cls(analyse=analyse, urls=urls)


def analysis_enabled() -> bool:
    """Whether videos are analysed (``OP_VIDEO_ANALYSE``, on by default): the one variable the tile and detail
    words read, so a wrong engine address never fails a page."""
    mode: AnalyseMode = env_choice('OP_VIDEO_ANALYSE', get_args(AnalyseMode), DEFAULT_ANALYSE)
    return mode == 'on'


def video_object_model() -> str:
    """The object detector a video's analysis runs by default (``OP_VIDEO_OBJECT_MODEL``, the variable the engine
    reads too, so the request and the engine's own default never differ): the job states it in every request to
    an engine that takes a task statement."""
    return env_str('OP_VIDEO_OBJECT_MODEL', DEFAULT_OBJECT_MODEL)
