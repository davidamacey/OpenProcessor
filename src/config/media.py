"""The media settings of "a video on the map": whether the server offers a GPU transcode and how
much store the prepared video versions may use. Read once by the caller; a value that cannot be
used refuses the start naming the variable (``EnvError``), so a typo never runs on a default."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Self, get_args

from src.config.env import env_choice, env_int


TranscodeMode = Literal['nvenc', 'off']

DEFAULT_TRANSCODE: TranscodeMode = 'nvenc'
DEFAULT_CACHE_MAX_GB = 50


@dataclass(frozen=True)
class MediaSettings:
    transcode: TranscodeMode
    cache_max_gb: int

    @classmethod
    def from_env(cls) -> Self:
        """``OP_MEDIA_TRANSCODE`` (``nvenc`` or ``off``) and ``OP_MEDIA_CACHE_MAX_GB`` (above 0)."""
        return cls(
            transcode=env_choice('OP_MEDIA_TRANSCODE', get_args(TranscodeMode), DEFAULT_TRANSCODE),
            cache_max_gb=env_int('OP_MEDIA_CACHE_MAX_GB', DEFAULT_CACHE_MAX_GB, minimum=1),
        )
