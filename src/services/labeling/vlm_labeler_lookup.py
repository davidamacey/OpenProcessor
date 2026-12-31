"""The "What is this?" question to the VLM endpoint: one picture and one fixed question in, one JSON object out.

Split out of ``vlm_labeler.py``. The question, the reply shape ``{name, scientific_name, sure}``, the 256-token
reply bound and the 90 s bound are the ones run RQ12 measured (``docs/research/lookup_eval.md``). The caller
decides whether the picture may go to this endpoint (``vlm_url_policy.on_this_host``); this file only asks.
Nothing of the reply is logged.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Final

from src.core.logging import get_logger
from src.services.labeling.vlm_client import extract_message_content
from src.services.labeling.vlm_labeler_core import CHAT_CALL_ERRORS, VlmLabelerCore, _b64_jpeg
from src.services.labeling.vlm_models import VlmRequestRejectedError, VlmTransportError
from src.services.labeling.vlm_reply_parse import _strip_markdown_fences


logger = get_logger(__name__)

LOOKUP_QUESTION: Final = (
    'What is the main plant, animal or landmark in this photo? Answer with its common name, then its '
    "scientific name if it is a plant or animal, in at most 30 words; say 'not sure' if you cannot tell."
)
LOOKUP_SYSTEM: Final = (
    'You answer a question about an image with JSON only: '
    '{"name": str, "scientific_name": str, "sure": bool}.'
)
LOOKUP_MAX_TOKENS: Final = 256
LOOKUP_TIMEOUT_S: Final = 90.0
"""The whole call, retries included; inside the job's soft limit."""
NOT_SURE: Final = 'not sure'
CUT_MARK: Final = '…'

_PICTURE_REFUSED: Final = frozenset({400, 413, 415, 422})
"""The refusals that are about what was sent (this picture); every other one is about the endpoint."""
_ENDPOINT_ERRORS: Final[tuple[type[Exception], ...]] = (*CHAT_CALL_ERRORS, TimeoutError)


class LookUpOps(VlmLabelerCore):
    """One picture and one question in; the JSON object of the reply out."""

    async def look_up(self, jpeg: bytes, system: str, user: str) -> dict[str, Any] | None:
        """:meth:`answer_about` for a caller that treats a failed endpoint as no answer too."""
        try:
            return await self.answer_about(jpeg, system, user)
        except VlmTransportError:
            return None

    async def answer_about(self, jpeg: bytes, system: str, user: str) -> dict[str, Any] | None:
        """The JSON object the model answers to ``user`` about ``jpeg``; ``None`` when this picture got no
        usable answer (the endpoint refused it, or the reply is not one object), so no answer is never read
        as an answer. Only the type of a failure is logged, never the reply.

        Raises:
            VlmTransportError: the endpoint failed: not reached, 5xx, no answer within
                :data:`LOOKUP_TIMEOUT_S`, or a refusal that is not about the picture (key, model).
        """
        payload = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': system},
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': user},
                        {
                            'type': 'image_url',
                            'image_url': {'url': f'data:image/jpeg;base64,{_b64_jpeg(jpeg)}'},
                        },
                    ],
                },
            ],
            **self._sampling_kwargs(),
            'max_tokens': LOOKUP_MAX_TOKENS,
            **self._json_mode_kwargs(),
        }
        try:
            async with asyncio.timeout(LOOKUP_TIMEOUT_S):
                response = await self._post_chat(payload)
        except VlmRequestRejectedError as exc:
            _log_failure(exc)
            if exc.status in _PICTURE_REFUSED:
                return None
            raise VlmTransportError(str(exc)) from exc
        except _ENDPOINT_ERRORS as exc:
            _log_failure(exc)
            raise VlmTransportError(type(exc).__name__) from exc
        try:
            parsed = json.loads(_strip_markdown_fences(extract_message_content(response)))
        except ValueError as exc:
            _log_failure(exc)
            return None
        return parsed if isinstance(parsed, dict) else None


def _log_failure(exc: Exception) -> None:
    logger.warning('vlm_labeler.look_up_failed', error_type=type(exc).__name__)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ''


def cut_at_word(text: str, limit: int) -> str:
    """``text`` within ``limit`` characters, cut at a word and marked with :data:`CUT_MARK`."""
    if len(text) <= limit:
        return text
    budget = limit - len(CUT_MARK)
    head = text[:budget]
    if not text[budget].isspace() and ' ' in head:
        head = head.rsplit(' ', 1)[0]
    return head.rstrip() + CUT_MARK


def answer_of(reply: dict[str, Any], limit: int) -> str:
    """The text a person reads for a model's reply: "name (scientific name)", or :data:`NOT_SURE` when the
    model was not sure or named nothing, at most ``limit`` characters."""
    name = _text(reply.get('name'))
    if reply.get('sure') is False or not name or name.casefold() == NOT_SURE:
        return NOT_SURE
    scientific = _text(reply.get('scientific_name'))
    return cut_at_word(f'{name} ({scientific})' if scientific else name, limit)
