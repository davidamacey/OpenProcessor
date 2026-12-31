"""Transport core of the VLM labeler: construction, lifecycle, the chat POST and the health probe.

Split out of ``vlm_labeler.py``. The operation families (classify, verify, visibility,
combined) subclass :class:`VlmLabelerCore`; ``vlm_labeler.VlmLabeler`` composes them.
"""

from __future__ import annotations

import asyncio
import base64
import time
from functools import cache
from typing import TYPE_CHECKING, Any, Protocol, Self

import httpx

from src.core.logging import get_logger
from src.domain.jpeg_markers import jpeg_size
from src.domain.vlm_image_budget import MIN_IMAGE_TOKENS, image_budget, image_tokens, pack_images
from src.services.curation.ops_metrics import record_vlm_request
from src.services.labeling.contact_sheet import (
    LABEL_SHEET_COLUMNS,
    build_label_sheet,
    label_sheet_size,
)
from src.services.labeling.vlm_client import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_IMAGES_PER_CALL,
    DEFAULT_MODEL,
    DEFAULT_OPEN_IMAGES_PER_CALL,
    DEFAULT_REQUESTS_PER_SECOND,
    RETRY_MAX_ATTEMPTS,
    VlmIdentity,
    _TokenBucket,
    build_auth_headers,
    build_http_client,
    capture_chat,
    extract_message_content,
    post_chat_with_retry,
    record_chat_exchange,
    sampling_kwargs,
)
from src.services.labeling.vlm_endpoint_probe import solid_jpeg
from src.services.labeling.vlm_endpoints import VlmEndpointUnavailableError
from src.services.labeling.vlm_models import VlmHealth, VlmRequestRejectedError
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK, PromptPack
from src.services.labeling.vlm_sheet import SHEET_CELLS, SHEET_CROP_PX, sheet_text
from src.services.labeling.vlm_usage import record_call
from src.utils.upstream_errors import describe_upstream_error


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from src.domain.vlm_image_budget import ImageLimit
    from src.services.labeling.vlm_endpoint_body import Provider
    from src.services.labeling.vlm_pinning import AddressPin


logger = get_logger(__name__)

#: What one chat call raises (``post_chat_with_retry`` and the egress check before it): an httpx
#: transport or status error (``HTTPError``, after the tenacity retries), a reply that is not JSON
#: (``resp.json()`` raises a ``ValueError``) and the egress refusal (``VlmEndpointUnavailableError``,
#: which covers ``VlmEndpointDeniedError``). Anything else is a bug and must surface.
CHAT_CALL_ERRORS: tuple[type[Exception], ...] = (
    httpx.HTTPError,
    ValueError,
    VlmEndpointUnavailableError,
)

#: With a provider's 4xx: for the probes, which report it as their reason, and for a caller that
#: must tell a refused call from a dead one.
CHAT_ERRORS_AND_REFUSAL: tuple[type[Exception], ...] = (*CHAT_CALL_ERRORS, VlmRequestRejectedError)


@cache
def _neutral_picture_url() -> str:
    """A 64 px gray JPEG, made once: what the picture probe sends instead of a crop."""
    return f'data:image/jpeg;base64,{_b64_jpeg(solid_jpeg((128, 128, 128)))}'


def _with_neutral_pictures(payload: Mapping[str, Any]) -> dict[str, Any]:
    """``payload``, a chat request, with every picture in it replaced by the neutral one."""

    def neutral(part: dict[str, Any]) -> dict[str, Any]:
        if part.get('type') != 'image_url':
            return part
        return {**part, 'image_url': {**part['image_url'], 'url': _neutral_picture_url()}}

    messages = [
        {**m, 'content': [neutral(part) for part in m['content']]}
        if isinstance(m['content'], list)
        else m
        for m in payload['messages']
    ]
    return {**payload, 'messages': messages}


# vLLM's ``json_object`` grammar only admits an object, so every batched
# class prompt asks for the per-image array wrapped in ``{"results": ...}``.
_RESULTS_ENVELOPE = 'Wrap the array in one JSON object: {"results": [ ...one entry per image... ]}.'


def _b64_jpeg(data: bytes) -> str:
    """Base64-encode JPEG bytes (no data: prefix)."""

    return base64.b64encode(data).decode('ascii')


class _HasJpeg(Protocol):
    @property
    def jpeg_bytes(self) -> bytes: ...


def _image_part(jpeg: bytes) -> dict[str, Any]:
    return {
        'type': 'image_url',
        'image_url': {'url': f'data:image/jpeg;base64,{_b64_jpeg(jpeg)}'},
    }


async def class_call_content[T: _HasJpeg](
    text: str, chunk: list[T], *, on_sheet: bool
) -> list[dict[str, Any]]:
    """The user content of a class call: the text, then an image per crop or the one sheet of them."""
    if not on_sheet:
        return [{'type': 'text', 'text': text}, *(_image_part(c.jpeg_bytes) for c in chunk)]
    sheet = await asyncio.to_thread(build_label_sheet, [c.jpeg_bytes for c in chunk])
    return [
        {'type': 'text', 'text': sheet_text(len(chunk), LABEL_SHEET_COLUMNS) + text},
        _image_part(sheet),
    ]


class VlmLabelerCore:
    """Async client for an OpenAI-compatible vision-chat VLM endpoint."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: str = DEFAULT_API_KEY,
        max_images_per_call: int = DEFAULT_MAX_IMAGES_PER_CALL,
        requests_per_second: float = DEFAULT_REQUESTS_PER_SECOND,
        # 60s was tuned for an under-loaded upstream. Under heavy
        # concurrency, per-call latency can climb to 30-90s when KV
        # cache is saturated. 240s gives the worst-case batched
        # verify-and-read call room to finish without dropping the
        # request.
        timeout_s: float = 240.0,
        client: httpx.AsyncClient | None = None,
        pack: PromptPack = GENERIC_ITEM_PACK,
        *,
        usage_source: str | None,
        hard_cap: int | None = None,
        json_mode: bool = True,
        temperature: float | None = 0.0,
        provider: Provider = 'vllm',
        open_images_per_call: int | None = None,
        identity: VlmIdentity | None = None,
        egress_check: Callable[[], Awaitable[None]] | None = None,
        pin: AddressPin | None = None,
        context_tokens: int | None = None,
        fixed_image_tokens: int | None = None,
        sheet_limit: ImageLimit | None = None,
    ) -> None:
        if base_url and not model:
            raise ValueError(
                f'OP_VLM_MODEL is required when a VLM URL is set (base_url={base_url!r}); '
                'there is no default model id.'
            )
        if max_images_per_call < 1:
            raise ValueError('max_images_per_call must be >= 1')
        # Hard cap = the endpoint's own per-prompt image limit
        # (``labeler_for`` passes the registered endpoint's
        # ``max_images_per_call``); ``None`` keeps the deployment env cap
        # (OP_VLM_MAX_IMAGES_PER_CALL), so even an explicit caller value
        # can't exceed what the serving engine accepts per prompt.
        _max_hard = DEFAULT_MAX_IMAGES_PER_CALL if hard_cap is None else hard_cap
        if max_images_per_call > _max_hard:
            logger.warning(
                'vlm_labeler.max_images_clamped',
                requested=max_images_per_call,
                clamped_to=_max_hard,
                reason=(
                    f'vlm_labeler hard cap is {_max_hard} (the endpoint image limit); '
                    "align it with your VLM deployment's per-prompt image limit."
                ),
            )
            max_images_per_call = _max_hard

        self._egress_check = egress_check
        # Who the calls are billed to in ``vlm_usage_hourly``; ``None`` for a reachability or
        # test probe, which is not a workload.
        self.usage_source = usage_source
        self.json_mode = json_mode
        self.temperature = temperature
        self.provider = provider
        self.open_images_per_call = (
            DEFAULT_OPEN_IMAGES_PER_CALL if open_images_per_call is None else open_images_per_call
        )
        self.identity = identity or VlmIdentity(endpoint_ref='', model=model)
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key
        self.max_images_per_call = max_images_per_call
        self._image_budget = image_budget(context_tokens)
        self._fixed_image_tokens = fixed_image_tokens
        # Set: class calls show four crops on one sheet, when the sheet is within it.
        self._sheet_limit = sheet_limit
        self.requests_per_second = requests_per_second
        self.timeout_s = timeout_s
        self._pack = pack
        # Optional class-name list used by ``label_combined`` callers so
        # they don't have to thread the registry through every call
        # site. Set externally after init. ``name_to_id`` maps the
        # resolved name back to the registry's authoritative class_id —
        # needed because reply.class_id is the *index* into
        # ``class_names`` (which is filtered for non-deprecated
        # entries), not a registry id.
        self.class_names: list[str] = []
        self.name_to_id: dict[str, int] = {}

        self._bucket = _TokenBucket(rate=requests_per_second)
        self._client = client or build_http_client(timeout_s, pin=pin)
        self._owns_client = client is None

    # ----- batching -----

    def _image_cost(self, jpeg: bytes) -> int:
        try:
            size = jpeg_size(jpeg)
        except ValueError:  # not a JPEG: the server refuses it, whatever it is counted as
            return MIN_IMAGE_TOKENS
        return image_tokens(size, self._fixed_image_tokens)

    def _fit_chunks[T: _HasJpeg](self, crops: list[T], per_call: int) -> list[list[T]]:
        """``crops`` in calls of at most ``per_call`` images (never above the endpoint's limit) whose
        vision tokens fit the served context: a large crop lowers the count, it is not shrunk."""
        slices = pack_images(
            [self._image_cost(c.jpeg_bytes) for c in crops],
            max_images=max(1, min(per_call, self.max_images_per_call)),
            budget=self._image_budget,
        )
        return [crops[start:end] for start, end in slices]

    @property
    def crop_max_side(self) -> int | None:
        """The long side the crops of a class call are to be cut at, so that four fit a sheet; ``None``
        when they go as separate images."""
        return SHEET_CROP_PX if self._sheet_limit is not None else None

    def _fits_sheet[T: _HasJpeg](self, crops: list[T]) -> bool:
        if self._sheet_limit is None or len(crops) < 2:
            return False
        try:
            size = label_sheet_size([jpeg_size(c.jpeg_bytes) for c in crops])
        except ValueError:
            return False
        return self._sheet_limit.holds(size) and image_tokens(size) <= self._image_budget

    def _plan_calls[T: _HasJpeg](self, crops: list[T], per_call: int) -> list[tuple[list[T], bool]]:
        """The crops of each class call and whether they go on one sheet. Crops whose sheet the model would
        resize go as separate images: a cell is never made smaller."""
        if self._sheet_limit is None:
            return [(chunk, False) for chunk in self._fit_chunks(crops, per_call)]
        calls: list[tuple[list[T], bool]] = []
        for start in range(0, len(crops), SHEET_CELLS):
            group = crops[start : start + SHEET_CELLS]
            if self._fits_sheet(group):
                calls.append((group, True))
            else:
                calls.extend((chunk, False) for chunk in self._fit_chunks(group, per_call))
        return calls

    # ----- lifecycle -----

    def client_closer(self) -> Callable[[], Awaitable[None]]:
        """A callable that closes the owned HTTP client and does not reference
        this labeler (so it can run from the labeler's own finalizer)."""
        client = self._client
        if not self._owns_client:

            async def _nothing() -> None:
                return None

            return _nothing
        return client.aclose

    async def aclose(self) -> None:
        """Close the underlying httpx client (if owned)."""

        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    # ----- HTTP plumbing -----

    def _json_mode_kwargs(self) -> dict[str, Any]:
        """``response_format: json_object`` for every payload, unless the
        endpoint rejects it (some OpenAI-compatible servers 400 on it).
        The one place that key is added."""
        return {'response_format': {'type': 'json_object'}} if self.json_mode else {}

    def _sampling_kwargs(self) -> dict[str, float]:
        """The endpoint's ``temperature`` entry (none when it takes none); the one place
        every payload gets it from."""
        return sampling_kwargs(self.temperature)

    @property
    def _headers(self) -> dict[str, str]:
        return build_auth_headers(self.api_key, self.provider)

    async def _post_chat(
        self,
        payload: dict[str, Any],
        *,
        attempts: int = RETRY_MAX_ATTEMPTS,
        record_usage: bool = True,
    ) -> dict[str, Any]:
        """POST /chat/completions with retry on 5xx + connection errors.

        ``egress_check`` (the factory's) runs first and raises to refuse the
        send: a host's DNS can change after the endpoint was validated."""

        started = time.monotonic()
        try:
            if self._egress_check is not None:
                await self._egress_check()
            url = f'{self.base_url}/chat/completions'
            response = await post_chat_with_retry(
                self._client, url, self._headers, payload, self._bucket, attempts=attempts
            )
        except Exception as exc:
            record_vlm_request(self.model, 'error', time.monotonic() - started)
            record_chat_exchange(payload, None, describe_upstream_error(exc))
            raise
        record_vlm_request(self.model, 'ok', time.monotonic() - started, response)
        record_chat_exchange(payload, response)
        if record_usage:
            await record_call(
                endpoint_name=self.identity.endpoint_ref.rpartition('@')[0],
                source=self.usage_source,
                payload=payload,
                response=response,
            )
        return response

    # ----- public API -----

    async def accepts_a_picture(self, refused: Mapping[str, Any]) -> bool:
        """Whether ``refused``, a refused call, gets through with only its pictures replaced by a
        neutral one. A refusal of its words, a parameter, the model, the key or the account fails
        here too; only otherwise is it held against the pictures. One try."""
        payload = _with_neutral_pictures(refused)
        with capture_chat():  # the probe is not part of an exchange a caller is recording
            try:
                await self._post_chat(payload, attempts=1, record_usage=False)
            except CHAT_ERRORS_AND_REFUSAL as exc:
                logger.warning(
                    'vlm_labeler.picture_probe_failed',
                    model=self.model,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                return False
        return True

    async def health(self) -> VlmHealth:
        """Return a lightweight reachability probe.

        Issues a 1-token "reply OK" prompt; if any error happens the probe
        marks the service unreachable and surfaces ``last_error``.
        """

        payload = {
            'model': self.model,
            'messages': [{'role': 'user', 'content': 'reply with the single word OK'}],
            'max_tokens': 4,
            **self._sampling_kwargs(),
        }
        try:
            resp = await self._post_chat(payload, attempts=1, record_usage=False)
            _ = extract_message_content(resp)
            return VlmHealth(reachable=True, model=self.model, last_error=None)
        except CHAT_ERRORS_AND_REFUSAL as exc:
            logger.warning(
                'vlm_labeler.health_failed',
                model=self.model,
                base_url=self.base_url,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            return VlmHealth(
                reachable=False, model=self.model, last_error=describe_upstream_error(exc)
            )
