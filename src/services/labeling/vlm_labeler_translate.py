"""The query translation to the VLM endpoint: a few typed words in, one JSON object ``{"english": ...}`` out.

Split out of ``vlm_labeler.py``. The request is the one run RQ4 measured (``docs/research/multilingual_search_eval.md``):
text only, greedy, thinking off, 128 reply tokens, JSON mode (in free text the small catalogue rows plan out
loud and reach the token bound before they answer). The caller decides whether the words may go to this
endpoint (``vlm_url_policy.on_this_host``); this file only asks. Neither the words nor the reply is logged.

``response_format`` is the OpenAI chat field (https://platform.openai.com/docs/api-reference/chat/create), mapped by
vLLM to its structured outputs (https://docs.vllm.ai/en/v0.19.1/features/structured_outputs.html);
``chat_template_kwargs`` is a vLLM extra parameter of its OpenAI-compatible server
(https://docs.vllm.ai/en/v0.19.1/serving/openai_compatible_server.html) and goes to no other provider.
"""

from __future__ import annotations

import asyncio
import json
from typing import Final

from src.core.logging import get_logger
from src.services.labeling.vlm_client import extract_message_content
from src.services.labeling.vlm_labeler_core import CHAT_CALL_ERRORS, VlmLabelerCore
from src.services.labeling.vlm_models import VlmRequestRejectedError
from src.services.labeling.vlm_reply_parse import _strip_markdown_fences


logger = get_logger(__name__)

TRANSLATE_SYSTEM: Final = (
    "Translate the user's {language} text to English. Reply with the English translation only."
    ' Reply with a JSON object {{"english": "..."}}.'
)
TRANSLATE_MAX_TOKENS: Final = 128
TRANSLATE_TIMEOUT_S: Final = 2.0
"""The bound of one translation inside a search request (about three times RQ4's p95 on a loaded host)."""
ENGLISH_MAX_CHARS: Final = 500

_NO_TRANSLATION_ERRORS: Final[tuple[type[Exception], ...]] = (
    *CHAT_CALL_ERRORS,
    VlmRequestRejectedError,
    TimeoutError,
)


def parse_english(content: str) -> str | None:
    """The ``english`` of a reply that is one JSON object with a non-empty string ``english`` of at most
    :data:`ENGLISH_MAX_CHARS` characters, whitespace collapsed; ``None`` for anything else."""
    try:
        parsed = json.loads(_strip_markdown_fences(content))
    except ValueError:
        return None
    value = parsed.get('english') if isinstance(parsed, dict) else None
    if not isinstance(value, str):
        return None
    english = ' '.join(value.split())
    return english if english and len(english) <= ENGLISH_MAX_CHARS else None


class TranslateOps(VlmLabelerCore):
    """Typed words in; their English out."""

    async def translate_to_english(self, text: str, language_name: str) -> str | None:
        """The English of ``text``, which is in ``language_name``; ``None`` when the call failed or took
        over :data:`TRANSLATE_TIMEOUT_S` or the reply is not one object with an ``english`` string, so no
        translation is never read as one. One attempt. Only the type of a failure is logged."""
        payload = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': TRANSLATE_SYSTEM.format(language=language_name)},
                {'role': 'user', 'content': text},
            ],
            **self._sampling_kwargs(),
            'max_tokens': TRANSLATE_MAX_TOKENS,
            **self._json_mode_kwargs(),
            **(
                {'chat_template_kwargs': {'enable_thinking': False}}
                if self.provider == 'vllm'
                else {}
            ),
        }
        try:
            async with asyncio.timeout(TRANSLATE_TIMEOUT_S):
                response = await self._post_chat(payload, attempts=1)
            return parse_english(extract_message_content(response))
        except _NO_TRANSLATION_ERRORS as exc:
            logger.warning('vlm_labeler.translate_failed', error_type=type(exc).__name__)
            return None
