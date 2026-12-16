"""The media settings of "a video on the map": how much store the prepared video versions may use. Read once by the
caller; a value that cannot be used refuses the start naming the variable (``EnvError``), so a typo never runs on a
default. Whether the server offers a GPU transcode is a server setting (``videos.transcode``, Settings, Server
settings, Videos), read by the route or task and passed down as :func:`transcode_on`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from src.config.env import env_int


if TYPE_CHECKING:
    from src.schemas.curation.admin_settings import VideoSettings

DEFAULT_CACHE_MAX_GB = 50


@dataclass(frozen=True)
class MediaSettings:
    cache_max_gb: int

    @classmethod
    def from_env(cls) -> Self:
        """``OP_MEDIA_CACHE_MAX_GB`` (above 0)."""
        return cls(cache_max_gb=env_int('OP_MEDIA_CACHE_MAX_GB', DEFAULT_CACHE_MAX_GB, minimum=1))


def transcode_on(videos: VideoSettings) -> bool:
    """Whether the server offers a GPU transcode."""
    return videos.transcode == 'nvenc'
