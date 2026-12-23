"""Re-load promoted models into the frame engine after it restarts.

Split out of :mod:`src.services.training.model_promote`.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from src.clients.engine_control import EngineControl, EngineControlError
from src.core.logging import get_logger
from src.services.models import residency
from src.services.training import model_registry
from src.services.training.model_promote import ModelPromoter
from src.services.training.promote_errors import ModelLoadError
from src.services.training.unload_marker import UNLOADED_MARKER


logger = get_logger(__name__)


async def _ready_names() -> set[str]:
    """The READY models of the engine's repository index.

    Raises:
        EngineControlError: the engine cannot be asked.
    """
    return {row['name'] for row in await EngineControl().index() if row['state'] == 'READY'}


async def reload_promoted_models(
    promoter: ModelPromoter | None = None, *, honor_unloaded: bool = True
) -> dict[str, Any]:
    """Re-load every promoted model the engine doesn't report READY.

    The engine, in explicit-control mode, only loads its start list
    at startup. A model promoted through this module stays on disk (its live
    ``promotions`` row is how it is found) but drops to UNAVAILABLE after
    any engine restart until someone loads it again. Call this
    from ``op.periodic.reload_promoted`` (every 15 s) and from ``POST /train/reload_promoted``,
    so an engine restart doesn't silently strand every previously-promoted model.

    A model the server settings turned off is not loaded by either caller, nor is one whose promote is still
    building its engines: the promote loads it itself, or withdraws it when it is stopped.

    A model an operator unloaded on purpose (``UNLOADED_MARKER``) stays
    unloaded unless ``honor_unloaded`` is false (the explicit
    ``POST /train/reload_promoted``, which loads it and clears the marker).

    Best-effort throughout: a scan failure, an unreachable engine, or a
    single model's load failure is logged and folded into the return
    value rather than raised, so a tick never fails on an unreachable engine.
    """
    p = promoter or ModelPromoter()
    try:
        live = await model_registry.all_live()
        # read second: a promotion in ``live`` whose job is not in here has been built or withdrawn
        building = await model_registry.names_being_built()
    except SQLAlchemyError as exc:
        logger.warning('reload_promoted_models_scan_failed', error=str(exc))
        return {'status': 'error', 'error': str(exc), 'reloaded': [], 'failed': []}

    off = await residency.turned_off()
    promoted_names = [
        name
        for name in (m.promotion.served_name for m in live)
        if name not in off
        and name not in building
        and (p.engine_models_dir / name).is_dir()
        and not (honor_unloaded and (p.engine_models_dir / name / UNLOADED_MARKER).exists())
    ]
    if not promoted_names:
        return {'status': 'ok', 'reloaded': [], 'failed': []}

    try:
        ready_names = await _ready_names()
    except EngineControlError as exc:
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
        except ModelLoadError as exc:
            logger.warning('reload_promoted_model_failed', name=name, error=str(exc))
            ok = False
        (reloaded if ok else failed).append(name)

    if reloaded or failed:
        logger.info('reload_promoted_models_done', reloaded=reloaded, failed=failed)
    return {'status': 'ok', 'reloaded': reloaded, 'failed': failed}
