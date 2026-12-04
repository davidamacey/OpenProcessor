"""Whether video analysis is running on this server (chapter 14).

The one-minute dispatch tick (``services/periodic/video_dispatch.py``) asks every video engine for its
``Status`` and publishes whether any is ready to the Valkey key :data:`ENGINES_READY_KEY` with an expiry
(https://valkey.io/commands/set/), the way the service reachability is published
(:mod:`src.services.resource_links`). A page only reads the key: it never calls an engine, so a wrong
address or a stopped engine never fails or slows a page. A key that is missing, expired or unreadable means
"not known to be down", so the words stay "waiting" until a tick has said otherwise.
"""

from __future__ import annotations

import redis

from src.config.video_engine import analysis_enabled
from src.core.logging import get_logger
from src.services import resource_links


logger = get_logger(__name__)

ENGINES_READY_KEY = 'op:video_engines_ready'
ENGINES_READY_TTL_S = 180
"""Three ticks (60 s each): a missed tick keeps the answer, a dead tick lets it expire."""


async def publish_engines_ready(*, ready: bool) -> None:
    """``SET op:video_engines_ready 1|0 EX 180``: what the tick's ``Status`` calls found. A Valkey that does
    not answer is logged and not raised: the tick still queues its jobs, and the old answer expires."""
    client = resource_links.valkey_client()
    try:
        await client.set(ENGINES_READY_KEY, '1' if ready else '0', ex=ENGINES_READY_TTL_S)
    except (redis.RedisError, OSError) as exc:
        logger.warning('video_engines_ready_unpublished', error=str(exc))
    finally:
        await client.aclose()


async def _known_down() -> bool:
    """``True`` only when the last tick found no engine ready; unknown (no key, no Valkey) is ``False``."""
    client = resource_links.valkey_client()
    try:
        raw = await client.get(ENGINES_READY_KEY)
    except (redis.RedisError, OSError) as exc:
        logger.warning('video_engines_ready_unreadable', error=str(exc))
        return False
    finally:
        await client.aclose()
    return raw == '0'


async def analysis_running() -> bool:
    """Whether videos are being analysed on this server: ``OP_VIDEO_ANALYSE`` is on and the last tick did not
    find every engine down. The ``on`` the tile and detail words read."""
    return analysis_enabled() and not await _known_down()
