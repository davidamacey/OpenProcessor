"""Re-load promoted models into the server that holds them after it restarts (Triton or the frame engine).

Split out of :mod:`src.services.training.triton_promote`.
"""

from __future__ import annotations

from typing import Any

import httpx
from sqlalchemy.exc import SQLAlchemyError

from src.clients.engine_control import EngineControl, EngineControlError
from src.clients.model_server import ModelFamilyError, ModelServer, server_for
from src.core.logging import get_logger
from src.services.training import model_registry
from src.services.training.promote_errors import TritonLoadError
from src.services.training.triton_promote import TritonPromoter
from src.services.training.triton_repo import UNLOADED_MARKER


logger = get_logger(__name__)


async def _ready_names(promoter: TritonPromoter, names: list[str]) -> set[str]:
    """The READY models among ``names``, each from the server that holds it (Triton's repository
    index, the engine's); a server is asked only when it holds one of them.

    Raises:
        httpx.HTTPError: Triton cannot be reached.
        EngineControlError: the engine cannot be asked.
    """
    held = {name: _server(name) for name in names}
    ready: set[str] = set()
    if ModelServer.TRITON in held.values():
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(f'{promoter.triton_http_url}/v2/repository/index')
        if resp.status_code == 200:
            ready |= {entry['name'] for entry in resp.json() if entry.get('state') == 'READY'}
        else:
            logger.warning('reload_promoted_models_index_failed', status=resp.status_code)
    if ModelServer.ENGINE in held.values():
        ready |= {row['name'] for row in await EngineControl().index() if row['state'] == 'READY'}
    return ready


def _server(name: str) -> ModelServer:
    try:
        return server_for(name)
    except ModelFamilyError:
        # a model whose model.json cannot be read is the engine's: its load will say why
        return ModelServer.ENGINE


async def reload_promoted_models(
    promoter: TritonPromoter | None = None, *, honor_unloaded: bool = True
) -> dict[str, Any]:
    """Re-load every promoted model its server doesn't report READY.

    A server in explicit-control mode (Triton, the frame engine) only loads its start list
    at startup. A model promoted through this module stays on disk (its live
    ``promotions`` row is how it is found) but drops to UNAVAILABLE after
    any Triton restart until someone POSTs ``/load`` again. Call this
    from ``op.periodic.reload_promoted`` (every 15 s) and from ``POST /train/reload_promoted``,
    so a Triton restart doesn't silently strand every previously-promoted model.

    A model an operator unloaded on purpose (``UNLOADED_MARKER``) stays
    unloaded unless ``honor_unloaded`` is false (the explicit
    ``POST /train/reload_promoted``, which loads it and clears the marker).

    Best-effort throughout: a scan failure, an unreachable Triton, or a
    single model's load failure is logged and folded into the return
    value rather than raised, so a tick never fails on an unreachable Triton.
    """
    p = promoter or TritonPromoter()
    try:
        live = await model_registry.all_live()
    except SQLAlchemyError as exc:
        logger.warning('reload_promoted_models_scan_failed', error=str(exc))
        return {'status': 'error', 'error': str(exc), 'reloaded': [], 'failed': []}

    promoted_names = [
        name
        for name in (m.promotion.triton_model_name for m in live)
        if (p.triton_models_dir / name).is_dir()
        and not (honor_unloaded and (p.triton_models_dir / name / UNLOADED_MARKER).exists())
    ]
    if not promoted_names:
        return {'status': 'ok', 'reloaded': [], 'failed': []}

    try:
        ready_names = await _ready_names(p, promoted_names)
    except (httpx.HTTPError, EngineControlError) as exc:
        logger.warning('reload_promoted_models_index_unreachable', error=str(exc))
        return {'status': 'error', 'error': str(exc), 'reloaded': [], 'failed': []}

    reloaded: list[str] = []
    failed: list[str] = []
    for name in promoted_names:
        if name in ready_names:
            continue
        try:
            # the tick (honor_unloaded) skipped every marked model, so it has no marker to clear
            # and runs on a read-only mount; only the explicit reload (the API) clears markers
            ok = await p._trigger_load(name, clear_marker=not honor_unloaded)
        except TritonLoadError as exc:
            logger.warning('reload_promoted_model_failed', name=name, error=str(exc))
            ok = False
        (reloaded if ok else failed).append(name)

    if reloaded or failed:
        logger.info('reload_promoted_models_done', reloaded=reloaded, failed=failed)
    return {'status': 'ok', 'reloaded': reloaded, 'failed': failed}
