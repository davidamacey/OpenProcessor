"""The one place a :class:`VlmLabeler` is constructed.

``labeler_for(endpoint, pack)`` builds -- and caches -- a labeler from a
resolved :class:`~src.services.labeling.vlm_endpoints.VlmEndpoint` and a
prompt pack. Every API route and the detection worker call it, so the
endpoint's image cap, JSON mode, timeout, rate limit and identity are applied
identically everywhere (``tests/test_vlm_construction_sites.py`` pins that
nothing else constructs one).

The cache key covers everything a labeler is built from: the endpoint's
``ref`` (revision-pinned, or body-hashed for ``env``/drafts), the resolved
JSON mode, the probe marker (a re-probe -- which is also how a rotated
secret is picked up -- changes it), and the pack's name and content hash.
Every labeler also re-checks its endpoint before sending, at most once per
:data:`_RECHECK_S` (:func:`_assert_may_connect`): a host's DNS can change
after the endpoint was validated, and a worker's or a cached labeler is long
lived. A refusal is sticky until the host is acceptable again (fail closed).
The check resolves the host once and the labeler's HTTP client is pinned to
that vetted answer (``vlm_pinning.py``): it never resolves the name itself, so
a DNS change between the check and the connect cannot redirect a request; a
re-check that passes re-pins to its own fresh answer.
A labeler the cache dropped keeps its HTTP client open for as long as anything
still references it (a long job, a call in flight) and is closed once the last
reference is gone, so a call is never cut off mid-request.

DNS lookups never run on the event loop: :func:`assert_may_connect` runs the
host check in a worker thread, and the labeler's own pre-send re-check awaits it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
import weakref
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.services.labeling.vlm_catalog import catalog_entry, catalog_entry_for_root
from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_endpoints import VlmEndpointUnavailableError, resolve_api_key
from src.services.labeling.vlm_labeler import VlmLabeler
from src.services.labeling.vlm_pinning import AddressPin
from src.services.labeling.vlm_sheet import documented_image_limit
from src.services.labeling.vlm_url_policy import (
    compute_locality,
    parse_endpoint_url,
    resolve_addresses,
    url_denial,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.services.labeling.vlm_endpoint_body import VlmEndpointBody
    from src.services.labeling.vlm_endpoints import VlmEndpoint
    from src.services.labeling.vlm_prompts import PromptPack

logger = get_logger(__name__)

_CACHE_MAX = 32
_RECHECK_S = 30.0
#: How long an async pre-check vouches for the endpoint, so the synchronous
#: build that follows it does not resolve DNS again on the event loop.
_PRECHECK_FRESH_S = 5.0
_PRECHECKED: dict[str, tuple[float, tuple[str, ...] | None]] = {}
_LABELERS: OrderedDict[tuple[Any, ...], VlmLabeler] = OrderedDict()
_CLOSING: set[asyncio.Task[None]] = set()


class VlmEndpointDeniedError(VlmEndpointUnavailableError):
    """The endpoint's URL is on the never-allowed list (SSRF policy)."""


def _pack_hash(pack: PromptPack) -> str:
    return hashlib.sha256(json.dumps(pack.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _loop_ref() -> weakref.ref[asyncio.AbstractEventLoop] | None:
    """A weak reference to the running loop, ``None`` for a caller with no loop (its labeler binds
    on first use). A dead reference equals only itself, so a new loop never matches an old key."""
    try:
        return weakref.ref(asyncio.get_running_loop())
    except RuntimeError:
        return None


def _drop_closed_loops() -> None:
    """Forget the labelers of loops that are closed or gone: their clients cannot be used."""
    for key in list(_LABELERS):
        ref = key[0]
        if ref is not None and ((loop := ref()) is None or loop.is_closed()):
            del _LABELERS[key]


def _cache_key(
    endpoint: VlmEndpoint, pack: PromptPack, usage_source: str | None
) -> tuple[Any, ...]:
    return (
        # A labeler's HTTP client pools connections of the loop that first used it, so the cache
        # is per loop: a Celery child runs every task in a loop of its own and must not be handed
        # the previous task's labeler ("Event loop is closed").
        _loop_ref(),
        endpoint.ref,
        usage_source,
        endpoint.json_mode_on,
        endpoint.probe_marker,
        pack.name,
        _pack_hash(pack),
        # The labeler carries the pack object, and the provenance stamp
        # reads the revision tag off it: two revisions with identical
        # bodies must not share a labeler or one would stamp the other's.
        getattr(pack, '_resolved_revision', None),
    )


def _start_close(close: Callable[[], Awaitable[None]]) -> None:
    async def _run() -> None:
        try:
            await close()
        except Exception as exc:
            logger.warning('vlm_labeler_close_failed', error=str(exc), exc_info=True)

    task = asyncio.get_running_loop().create_task(_run())
    _CLOSING.add(task)
    task.add_done_callback(_CLOSING.discard)


def _close_when_collected(
    loop: asyncio.AbstractEventLoop, close: Callable[[], Awaitable[None]]
) -> None:
    """Runs when the dropped labeler is garbage collected (any thread)."""
    with contextlib.suppress(RuntimeError):  # loop already closed: the client goes with it
        loop.call_soon_threadsafe(_start_close, close)


def _retire(labeler: VlmLabeler) -> None:
    """Close ``labeler``'s HTTP client once nothing references the labeler any
    more. A job that fetched it keeps it (and the client) alive however long
    it runs, and a call in flight holds it through its own frame."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # no loop (sync caller): the client is released with the labeler
    finalizer = weakref.finalize(labeler, _close_when_collected, loop, labeler.client_closer())
    finalizer.atexit = False


def vet_endpoint_body(body: VlmEndpointBody, *, is_env: bool) -> tuple[str, ...] | None:
    """Raise :class:`VlmEndpointDeniedError` unless ``body``'s host is, NOW,
    one this deployment may send crops to: not a never-allowed address, and
    (when it resolves outside the deployment) permitted by
    ``OP_VLM_EXTERNAL_POLICY`` and acknowledged on the endpoint. The same
    :func:`check_external` the validator runs; the ``env`` built-in is the
    operator's own choice and is not re-checked.

    Resolves the host ONCE and returns that answer: the addresses the
    connection must be pinned to (``None``: a literal IP, an alias or the env
    built-in, nothing to pin)."""
    from src.services.config_store.vlm_validation import check_external

    if is_env:
        return None
    addresses = resolve_addresses(body.base_url)
    denial = url_denial(body.base_url, addresses=addresses)
    if denial is not None:
        raise VlmEndpointDeniedError(denial.reason)
    locality = compute_locality(body.base_url, addresses=addresses)
    refusals = check_external(body, locality, is_env=False)
    if refusals:
        raise VlmEndpointDeniedError(refusals[0].message)
    return addresses


def _assert_may_connect(endpoint: VlmEndpoint) -> tuple[str, ...] | None:
    return vet_endpoint_body(endpoint.body, is_env=endpoint.source == 'env')


async def assert_may_connect(endpoint: VlmEndpoint) -> tuple[str, ...] | None:
    """:func:`_assert_may_connect` with its DNS lookups in a worker thread.
    A pass is remembered, with the vetted addresses, for
    :data:`_PRECHECK_FRESH_S`, so the synchronous :func:`labeler_for` an async
    caller makes next does not resolve again on the event loop (and pins to
    the very answer that was checked)."""
    if endpoint.source == 'env':
        return None
    addresses = await asyncio.to_thread(_assert_may_connect, endpoint)
    if len(_PRECHECKED) > 256:
        _PRECHECKED.clear()
    _PRECHECKED[endpoint.ref] = (time.monotonic(), addresses)
    return addresses


def _prechecked(endpoint: VlmEndpoint) -> tuple[bool, tuple[str, ...] | None]:
    hit = _PRECHECKED.get(endpoint.ref)
    if hit is None or time.monotonic() - hit[0] >= _PRECHECK_FRESH_S:
        return False, None
    return True, hit[1]


def _egress_check(endpoint: VlmEndpoint, pin: AddressPin | None) -> Callable[[], Awaitable[None]]:
    """The labeler's pre-send check: :func:`assert_may_connect`, throttled to
    once per :data:`_RECHECK_S` while it keeps passing. A pass re-pins the
    connection to the fresh vetted answer (a restarted container moves); a
    refusal leaves the pin as it was and keeps refusing."""
    checked_at = time.monotonic()

    async def check() -> None:
        nonlocal checked_at
        if time.monotonic() - checked_at < _RECHECK_S:
            return
        addresses = await assert_may_connect(endpoint)
        if pin is not None and addresses is not None:
            pin.update(addresses)
        checked_at = time.monotonic()

    return check


def image_limits(endpoint: VlmEndpoint) -> tuple[int | None, int | None]:
    """``(context tokens, fixed tokens per image)`` of the served model, from the probe and the catalog;
    ``None`` for what neither says."""
    entry = catalog_entry(endpoint.body.catalog_id) or catalog_entry_for_root(endpoint.model_id)
    probed = endpoint.last_probe.max_model_len if endpoint.last_probe else None
    if entry is None:
        return probed, None
    return probed or entry.max_model_len, entry.fixed_image_tokens


def _build(endpoint: VlmEndpoint, pack: PromptPack, usage_source: str | None) -> VlmLabeler:
    body = endpoint.body
    is_env = endpoint.source == 'env'
    fresh, addresses = _prechecked(endpoint)
    if not fresh:
        addresses = _assert_may_connect(endpoint)
    pin = (
        None if addresses is None else AddressPin(parse_endpoint_url(body.base_url).host, addresses)
    )
    key = resolve_api_key(body.api_key_ref, is_env_builtin=is_env)
    if key is None and body.api_key_ref is not None and not is_env:
        msg = f'endpoint {endpoint.name!r}: the secret {body.api_key_ref!r} is missing or empty'
        raise VlmEndpointUnavailableError(msg)
    context_tokens, fixed_image_tokens = image_limits(endpoint)
    return VlmLabeler(
        base_url=body.base_url,
        model=body.model,
        # ``EMPTY`` is the conventional placeholder for a server with no
        # auth; it is what the env built-in has always sent.
        api_key=key or 'EMPTY',
        max_images_per_call=body.max_images_per_call,
        requests_per_second=body.requests_per_second,
        timeout_s=body.timeout_s,
        pack=pack,
        hard_cap=body.max_images_per_call,
        json_mode=endpoint.json_mode_on,
        temperature=body.temperature,
        provider=body.provider,
        open_images_per_call=body.effective_open_images,
        identity=VlmIdentity(endpoint_ref=endpoint.ref, model=endpoint.model_id),
        egress_check=_egress_check(endpoint, pin),
        pin=pin,
        context_tokens=context_tokens,
        fixed_image_tokens=fixed_image_tokens,
        sheet_limit=(
            documented_image_limit(body, endpoint.model_id) if body.crop_layout == 'sheet' else None
        ),
        usage_source=usage_source,
    )


def labeler_for(endpoint: VlmEndpoint, pack: PromptPack, *, usage_source: str | None) -> VlmLabeler:
    """The cached labeler for ``(endpoint, pack, usage_source)``; built on first use.

    ``usage_source`` names who the calls are recorded under in ``vlm_usage_hourly``
    (``src.db.models.assist_loop.VLM_USAGE_SOURCES``); ``None`` records nothing (a probe)."""
    _drop_closed_loops()
    key = _cache_key(endpoint, pack, usage_source)
    cached = _LABELERS.get(key)
    if cached is not None:
        _LABELERS.move_to_end(key)
        return cached
    labeler = _build(endpoint, pack, usage_source)
    _LABELERS[key] = labeler
    while len(_LABELERS) > _CACHE_MAX:
        _retire(_LABELERS.popitem(last=False)[1])
    return labeler


def build_uncached_labeler(
    endpoint: VlmEndpoint, pack: PromptPack, *, usage_source: str | None
) -> VlmLabeler:
    """A labeler the caller owns and must ``aclose()`` (the worker's
    per-runtime labeler, whose lifetime is its runtime's)."""
    return _build(endpoint, pack, usage_source)


def reset_labeler_cache() -> None:
    """Test-only."""
    _LABELERS.clear()
    _PRECHECKED.clear()


__all__ = [
    'VlmEndpointDeniedError',
    'VlmIdentity',
    'assert_may_connect',
    'build_uncached_labeler',
    'labeler_for',
    'reset_labeler_cache',
    'vet_endpoint_body',
]
