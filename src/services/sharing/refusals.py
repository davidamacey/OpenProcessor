"""The two refusals of every share route: one 404 for every cause and a 410 for an expired link.

``not_found`` is the same body whatever the cause (an unknown share, one that is not yours, a revoked link, a
session of another link, a library being deleted, a share the database says is not live): nothing tells them
apart, so a refusal never says that a share exists. ``reason`` goes to the log only, as a code (never an id, a
key or a token).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.domain.share_words import SHARE_EXPIRED_WORDS, SHARE_NOT_FOUND_WORDS
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.core.exceptions import RequestRejectedError

logger = logging.getLogger(__name__)


def not_found(reason: str) -> RequestRejectedError:
    logger.info('share_refused reason=%s', reason)
    return rejection(404, 'share_not_found', SHARE_NOT_FOUND_WORDS)


def expired() -> RequestRejectedError:
    return rejection(410, 'share_expired', SHARE_EXPIRED_WORDS)
