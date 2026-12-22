"""Whether the served models a space needs are serving now, read fresh from the server.

The engine inventory in the registry says what was built; only the server says what is loaded.
The frame engine's model repository extension (``POST v2/repository/index``) answers each model with a
``state`` (``READY``, ``UNAVAILABLE``, ``LOADING``, ``UNLOADING``) and a ``reason``. A model that
is still loading is not "not installed": it gets its own code and a ``Retry-After``, so the caller
retries instead of rebuilding something that is fine. Nothing is cached: a read is one request.

Sources: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/protocol/extension_model_repository.html
and the served model management guide (explicit mode loads models after the server is live).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services.models.model_control import ModelControlService
from src.services.models.model_readiness import models_not_ready, unserved_models
from src.services.models.model_wait import load_unloaded_models
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

#: the frame engine states of a model that is on its way: the server will answer it soon.
TRANSITIONAL_STATES = frozenset({'LOADING', 'UNLOADING'})
#: Seconds a caller is told to wait before asking again (a TensorRT engine loads in tens of seconds).
RETRY_AFTER_S = 15


async def require_loaded(names: Sequence[str]) -> None:
    """Raise unless every served model in ``names`` is READY right now or unloaded and loadable: such
    a model is loaded here (``model_readiness.unserved_models``, the rule of ``/ready``). One already
    on its way up or down is refused with a ``Retry-After`` instead of being waited for in a request.

    Raises:
        EmbeddingSpaceError: ``embedding_model_loading`` (503, ``Retry-After``) when a model is
            loading or unloading; ``embedding_model_unavailable`` (503) when one failed to load,
            is not in the repository, or the frame engine cannot be asked (fail closed).
    """
    wanted = list(dict.fromkeys(names))
    try:
        index = await ModelControlService().get_repository_index()
    except UpstreamError as exc:
        msg = (
            f'The frame engine did not answer ({exc.reason}), so its models {", ".join(wanted)} '
            'cannot be shown ready'
        )
        raise EmbeddingSpaceError(
            'embedding_model_unavailable', msg, status=503, retry_after=RETRY_AFTER_S
        ) from exc
    bad, unloaded = unserved_models(index, wanted)
    bad += [m for m in models_not_ready(index, unloaded) if m['state'] in TRANSITIONAL_STATES]
    if not bad:
        if unloaded:
            await load_unloaded_models(unloaded)
        return
    described = ', '.join(f'{b["name"]} ({b["state"]})' for b in bad)
    if all(b['state'] in TRANSITIONAL_STATES for b in bad):
        msg = f'The frame engine is still loading its models: {described}. Try again shortly'
        raise EmbeddingSpaceError(
            'embedding_model_loading', msg, status=503, retry_after=RETRY_AFTER_S
        )
    reasons = '; '.join(f'{b["name"]}: {b["reason"]}' for b in bad if b['reason'])
    msg = f'Served models are not READY: {described}' + (f' ({reasons})' if reasons else '')
    raise EmbeddingSpaceError('embedding_model_unavailable', msg, status=503)
