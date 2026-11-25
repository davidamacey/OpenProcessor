"""Text-only questions to the VLM endpoint: words in, one JSON object out, never a picture.

Split out of ``vlm_labeler.py``. The library's memory-from-words job asks for a filter rule this way.
"""

from __future__ import annotations

import json
from typing import Any

from src.core.logging import get_logger
from src.services.labeling.vlm_client import extract_message_content
from src.services.labeling.vlm_labeler_core import CHAT_CALL_ERRORS, VlmLabelerCore
from src.services.labeling.vlm_reply_parse import _strip_markdown_fences


logger = get_logger(__name__)

TEXT_REPLY_MAX_TOKENS = 1024


class TextOps(VlmLabelerCore):
    """One system line and one user line in; the JSON object of the reply out."""

    async def ask_json(self, system: str, user: str) -> dict[str, Any] | None:
        """The JSON object the model answers to a text-only question; ``None`` when the call failed or
        the reply is not one object (no answer is never read as an answer). The request holds two
        strings and nothing else."""
        payload = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': user},
            ],
            **self._sampling_kwargs(),
            'max_tokens': TEXT_REPLY_MAX_TOKENS,
            **self._json_mode_kwargs(),
        }
        try:
            response = await self._post_chat(payload)
            parsed = json.loads(_strip_markdown_fences(extract_message_content(response)))
        except CHAT_CALL_ERRORS as exc:
            logger.warning(
                'vlm_labeler.ask_json_failed', error=str(exc), error_type=type(exc).__name__
            )
            return None
        return parsed if isinstance(parsed, dict) else None
