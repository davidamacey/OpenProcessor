"""Transport layer for an OpenAI-compatible vision-language-model endpoint.

Split out of the VLM labeler — this half owns
"how do I reliably POST to a ``/chat/completions`` endpoint", not "what
do I ask it". Generic: works against any OpenAI-shaped vision chat API.

Design notes
------------
- Per-process token-bucket rate limit so multiple labeler workers don't
  flood shared upstream capacity.
- Retry-with-backoff (tenacity) on transient 5xx, 408, 429 and connection errors; a 429 or 503
  that names a wait (``Retry-After``) is waited for, and a 429 for used-up credit or a spend
  limit is a refusal, not retried.
- ``VlmLabeler`` (``vlm_labeler_core.py``) owns the actual ``httpx.AsyncClient``
  instance (tests patch it directly), so ``post_chat_with_retry`` takes
  the client + bucket as arguments rather than owning them itself.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config.env import env_int, env_str
from src.core.logging import get_logger
from src.services.labeling.vlm_endpoint_body import ANTHROPIC_VERSION, Provider
from src.services.labeling.vlm_models import VlmRequestRejectedError
from src.services.labeling.vlm_pinning import PinnedTransport
from src.utils.http_download import parse_retry_after


if TYPE_CHECKING:
    from collections.abc import Iterator

    from tenacity import RetryCallState

    from src.services.labeling.vlm_pinning import AddressPin

logger = get_logger(__name__)


# Defaults (env-overridable). No hardcoded vendor model id: a
# deployment that sets OP_VLM_URL without OP_VLM_MODEL must fail loudly at
# VlmLabeler construction (see its __init__) rather than silently talking
# to some other deployment's model name.
DEFAULT_BASE_URL = env_str('OP_VLM_URL', '')
DEFAULT_MODEL = env_str('OP_VLM_MODEL', '')
DEFAULT_API_KEY = 'EMPTY'  # the placeholder an OpenAI-compatible server that checks no key accepts


@dataclass(frozen=True)
class VlmIdentity:
    """Who answered: stamped on every VLM-derived write.

    ``endpoint_ref`` is ``name@revision`` (or ``env@<sha12>``); ``model`` is
    the resolved model (the probe's ``root`` when known, else the served
    model id), so provenance stays true across a hot switch.
    """

    endpoint_ref: str
    model: str


def _env_max_images_per_call(default: int = 8) -> int:
    """Per-request image cap for every VLM call (``OP_VLM_MAX_IMAGES_PER_CALL``).

    Must be <= the serving engine's own per-prompt image limit (for vLLM,
    ``--limit-mm-per-prompt '{"image": N}'``) — a request carrying more
    images than that is rejected upstream with a 400. Also acts as the
    hard clamp :class:`VlmLabeler` applies to any explicit
    ``max_images_per_call``. A malformed value raises rather than falling
    back, since a silently-too-high cap turns into upstream 400s.
    """
    return env_int('OP_VLM_MAX_IMAGES_PER_CALL', default, minimum=1)


DEFAULT_MAX_IMAGES_PER_CALL = _env_max_images_per_call()


# Open-vocab labeling chunk size (label_or_propose_batch). The open-vocab
# prompt is denser than closed-vocab so a smaller default chunk avoids
# empty responses from smaller VLMs. Tunable via the
# OP_VLM_OPEN_IMAGES_PER_CALL env var (default 3; clamped to the
# labeler's max_images_per_call, i.e. OP_VLM_MAX_IMAGES_PER_CALL).
# Governs ONLY the open-vocab chunk size.
def _env_open_images_per_call(default: int = 3) -> int:
    return env_int('OP_VLM_OPEN_IMAGES_PER_CALL', default, minimum=1)


DEFAULT_OPEN_IMAGES_PER_CALL = _env_open_images_per_call()

# Per-process token-bucket rate limit. Override per call site via
# requests_per_second= when needed.
DEFAULT_REQUESTS_PER_SECOND = 500.0

# Retry budget: 3 attempts, exponential backoff to 60s.
RETRY_MAX_ATTEMPTS = 3
RETRY_WAIT_MIN_S = 1.0
RETRY_WAIT_MAX_S = 60.0


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------


class _TokenBucket:
    """Tiny asyncio-safe token bucket.

    One token = one upstream HTTP call. ``rate`` tokens are added per
    second up to ``capacity`` (== rate, so burst == 1 second of budget).
    """

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        self.rate = max(rate, 0.0001)
        self.capacity = capacity if capacity is not None else self.rate
        self._tokens = self.capacity
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        """Block until ``tokens`` are available, then deduct them."""

        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._last = now
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                deficit = tokens - self._tokens
                wait_s = deficit / self.rate
            await asyncio.sleep(wait_s)


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------


def build_http_client(
    timeout_s: float,
    *,
    max_connections: int | None = None,
    max_keepalive_connections: int | None = None,
    pin: AddressPin | None = None,
) -> httpx.AsyncClient:
    """Build a default ``httpx.AsyncClient`` sized for high-concurrency callers.

    The default pool (``max_connections=100``) is too small for a
    high-concurrency worker; callers that need more than the default
    should size it via env (``OP_VLM_HTTPX_MAX_CONNECTIONS`` /
    ``OP_VLM_HTTPX_KEEPALIVE``) or pass explicit values.

    ``pin`` connects only to the addresses that passed the URL policy (see
    ``vlm_pinning.py``). A pinned client ignores proxy environment variables:
    a proxy resolves the name itself, which would defeat the pin.
    """

    max_conn = max_connections or env_int('OP_VLM_HTTPX_MAX_CONNECTIONS', 512, minimum=1)
    keepalive = max_keepalive_connections or env_int('OP_VLM_HTTPX_KEEPALIVE', 128, minimum=1)
    limits = httpx.Limits(max_connections=max_conn, max_keepalive_connections=keepalive)
    # Never follow a redirect: an endpoint answering 3xx must not be able to
    # steer this client (and its bearer token) to another host (SSRF).
    if pin is not None:
        return httpx.AsyncClient(
            timeout=timeout_s,
            follow_redirects=False,
            transport=PinnedTransport(pin, limits=limits),
            trust_env=False,
        )
    return httpx.AsyncClient(timeout=timeout_s, limits=limits, follow_redirects=False)


def build_auth_headers(api_key: str, provider: Provider = 'vllm') -> dict[str, str]:
    """Build the ``/chat/completions`` request headers for ``api_key``.

    OpenAI-compatible servers (OpenWebUI / vLLM) accept any non-empty
    bearer token; the conventional placeholder is ``'EMPTY'``.
    """

    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    if provider == 'anthropic':
        headers['anthropic-version'] = ANTHROPIC_VERSION
    return headers


def sampling_kwargs(temperature: float | None) -> dict[str, float]:
    """The ``temperature`` payload entry, or nothing when the endpoint takes none."""
    return {} if temperature is None else {'temperature': temperature}


_RETRYABLE_HTTPX_EXCEPTIONS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
    httpx.PoolTimeout,
    httpx.ReadTimeout,
    httpx.ConnectTimeout,
)


_RETRYABLE_4XX = frozenset({408, 429})
_UPSTREAM_MESSAGE_CHARS = 500

#: The codes of a 429 that waiting does not end, used-up credit or a spend limit, as ``error.code``
#: or ``error.type`` (https://developers.openai.com/api/docs/guides/error-codes).
#: ``error.details.error_code`` is documented for Claude's Messages API only
#: (https://platform.claude.com/docs/en/api/errors). Its OpenAI compatibility endpoint, the one
#: called here, keeps OpenAI's error format
#: (https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk), so a Claude spend
#: cap may carry no code there and is then retried like any 429.
_FINAL_429_CODES = frozenset(
    {
        'credit_balance_exhausted',
        'organization_spend_limit_exceeded',
        'project_spend_limit_exceeded',
        'api_key_spend_limit_exceeded',
        'organization_usage_limit_exceeded',
        'insufficient_quota',
        'enforced_spend_limit_reached',
    }
)


def _error_object(resp: httpx.Response) -> dict[str, Any]:
    """The OpenAI-shaped ``error`` object of a refusal, or empty when the body has none."""
    try:
        error = resp.json().get('error')
    except (ValueError, AttributeError):
        return {}
    return error if isinstance(error, dict) else {}


def _upstream_message(resp: httpx.Response) -> str:
    """The provider's own error text: ``error.message`` when present."""
    return str(_error_object(resp).get('message') or resp.text)[:_UPSTREAM_MESSAGE_CHARS]


def _is_refusal(resp: httpx.Response) -> bool:
    """Whether the provider refused this request, so that sending it again changes nothing."""
    if not 400 <= resp.status_code < 500:
        return False
    if resp.status_code != 429:
        return resp.status_code not in _RETRYABLE_4XX
    error = _error_object(resp)
    details = error.get('details')
    codes = [error.get('code'), error.get('type')]
    if isinstance(details, dict):
        codes.append(details.get('error_code'))
    return any(str(code) in _FINAL_429_CODES for code in codes)


def _body_error(body: Any) -> Any:
    """The failure a 200 reply reports: ``error`` with no ``choices``, or on the first choice beside
    partial content (OpenRouter's ``response.error ?? response.choices[0].error``,
    https://openrouter.ai/docs/api_reference/errors-and-debugging)."""
    if not isinstance(body, dict):
        return None
    choices = body.get('choices')
    if not choices:
        return body.get('error')
    first = choices[0] if isinstance(choices, list) else None
    return first.get('error') if isinstance(first, dict) else None


def _as_status(resp: httpx.Response) -> httpx.Response:
    """A 200 that reports a failure, read as the status its ``error.code`` names; with no status it
    can name, as a 502 (a failed call). Any other response as it is."""
    if resp.status_code != 200:
        return resp
    try:
        error = _body_error(resp.json())
    except ValueError:
        return resp
    if not error:
        return resp
    if not isinstance(error, dict):
        error = {'message': str(error)}
    code = error.get('code')
    if str(code) in _FINAL_429_CODES:
        status = 429
    else:
        status = code if isinstance(code, int) and 400 <= code < 600 else 502
    headers = {k: resp.headers[k] for k in ('Retry-After',) if k in resp.headers}
    return httpx.Response(status, headers=headers, json={'error': error}, request=resp.request)


def _asked_wait(exc: BaseException | None) -> float | None:
    """The seconds a 429 or 503 asks to wait (``Retry-After``, RFC 9110 section 10.2.3)."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 503):
        return parse_retry_after(exc.response.headers.get('Retry-After'))
    return None


def _worth_retrying(exc: BaseException) -> bool:
    """A connection error, 408, 429 or 5xx. Not one that asks for a longer wait than ours: that is
    left to the caller's backoff."""
    if isinstance(exc, httpx.HTTPStatusError):
        asked = _asked_wait(exc)
        return asked is None or asked <= RETRY_WAIT_MAX_S
    return isinstance(exc, _RETRYABLE_HTTPX_EXCEPTIONS)


def _retry_wait(state: RetryCallState) -> float:
    """The wait the provider named, else exponential backoff."""
    asked = _asked_wait(state.outcome.exception() if state.outcome else None)
    if asked is not None:
        return asked
    return wait_exponential(multiplier=RETRY_WAIT_MIN_S, max=RETRY_WAIT_MAX_S)(state)


@dataclass(frozen=True)
class ChatExchange:
    """One upstream ``/chat/completions`` call as it was sent and answered.
    ``response`` is ``None`` (and ``error`` set) when the call failed."""

    payload: dict[str, Any]
    response: dict[str, Any] | None
    error: str | None = None


# Set only by ``capture_chat`` (the test-on-crop probe): the labeler records
# every exchange of the production call it is running, so the probe reports
# the prompt and raw reply of the very call that was parsed.
_CHAT_CAPTURE: ContextVar[list[ChatExchange] | None] = ContextVar('vlm_chat_capture', default=None)


@contextmanager
def capture_chat() -> Iterator[list[ChatExchange]]:
    """Record every chat exchange made by this task (and tasks it spawns)."""
    exchanges: list[ChatExchange] = []
    token = _CHAT_CAPTURE.set(exchanges)
    try:
        yield exchanges
    finally:
        _CHAT_CAPTURE.reset(token)


def record_chat_exchange(
    payload: dict[str, Any], response: dict[str, Any] | None, error: str | None = None
) -> None:
    """Append to the active :func:`capture_chat` list, if any."""
    exchanges = _CHAT_CAPTURE.get()
    if exchanges is not None:
        exchanges.append(ChatExchange(payload=payload, response=response, error=error))


async def post_chat_with_retry(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    bucket: _TokenBucket,
    *,
    attempts: int = RETRY_MAX_ATTEMPTS,
) -> dict[str, Any]:
    """POST ``payload`` to ``url`` with rate limiting and retries (:func:`_worth_retrying`);
    a refusal raises :class:`VlmRequestRejectedError` at once.

    ``attempts`` is the total tries; a reachability probe passes 1 so an endpoint
    that is not running is reported at once instead of after the retry backoff."""

    async def _attempt() -> dict[str, Any]:
        await bucket.acquire()
        resp = _as_status(await client.post(url, headers=headers, json=payload))
        if _is_refusal(resp):
            # The provider refused this request: say so, and do not retry it.
            raise VlmRequestRejectedError(resp.status_code, _upstream_message(resp), payload)
        # 5xx, 408 and 429 raise HTTPStatusError, which the retry below picks up.
        resp.raise_for_status()
        typed: dict[str, Any] = resp.json()
        return typed

    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=_retry_wait,
            retry=retry_if_exception(_worth_retrying),
            reraise=True,
        ):
            with attempt:
                return await _attempt()
    except RetryError as exc:  # pragma: no cover - reraise=True covers most cases
        last = exc.last_attempt.exception()
        if last is None:
            raise
        raise last from exc

    # AsyncRetrying always returns at least once with reraise=True; this
    # is unreachable but satisfies the type checker.
    raise RuntimeError('AsyncRetrying exited without producing a result')


def extract_message_content(response: dict[str, Any]) -> str:
    """Pull the assistant message text out of an OpenAI-shaped response."""

    try:
        choices = response['choices']
        if not choices:
            return ''
        content = choices[0]['message']['content']
        if isinstance(content, str):
            return content
        # Some servers return a list of content parts; concat the text ones.
        if isinstance(content, list):
            return ''.join(part.get('text', '') for part in content if isinstance(part, dict))
        return ''
    except (KeyError, TypeError, IndexError):
        return ''


def extract_reasoning_content(response: dict[str, Any]) -> str:
    """Pull the assistant's reasoning-channel text, or ``''``.

    A server running a reasoning parser (vLLM ``--reasoning-parser``)
    splits the model output into ``reasoning_content`` (``reasoning`` on
    newer releases) and ``content``. When the model never emits the
    end-of-thinking marker the parser leaves the whole answer -- JSON
    included -- in the reasoning channel and ``content`` empty (or a
    trailing fragment such as ``"]"``).
    """
    try:
        message = response['choices'][0]['message']
    except (KeyError, TypeError, IndexError):
        return ''
    if not isinstance(message, dict):
        return ''
    for key in ('reasoning_content', 'reasoning'):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ''


__all__ = [
    'DEFAULT_API_KEY',
    'DEFAULT_BASE_URL',
    'DEFAULT_MAX_IMAGES_PER_CALL',
    'DEFAULT_MODEL',
    'DEFAULT_OPEN_IMAGES_PER_CALL',
    'DEFAULT_REQUESTS_PER_SECOND',
    'RETRY_MAX_ATTEMPTS',
    'RETRY_WAIT_MAX_S',
    'RETRY_WAIT_MIN_S',
    'VlmIdentity',
    '_TokenBucket',
    'build_auth_headers',
    'build_http_client',
    'extract_message_content',
    'extract_reasoning_content',
    'post_chat_with_retry',
    'sampling_kwargs',
]
