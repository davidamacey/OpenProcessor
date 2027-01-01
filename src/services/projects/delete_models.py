"""Model-sharing checks and unload of the served models a deleted project owns.

Split out of ``delete.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.services.models.model_unload_guard import start_list_refusal
from src.services.rejections import rejection
from src.services.training import model_registry
from src.services.training.model_classes import owned_model_names


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord


logger = get_logger(__name__)


@dataclass(frozen=True)
class SharedModel:
    """One of the project's own live models that is shared with other projects."""

    name: str
    trained: bool
    """Trained in this project (``origin = 'trained'``): ``force`` does not pass it."""
    consumers: tuple[str, ...]


def trained_share_message(model: SharedModel) -> str:
    """The refusal for a model trained in this project that other projects use."""
    return (
        f'The model "{model.name}" was trained in this project and is shared with '
        f'{", ".join(model.consumers)}. Stop sharing it first.'
    )


async def _shared_model_users(record: ProjectRecord) -> list[SharedModel]:
    """§5.5 in_use guard: which of this project's own promoted models are shared with other
    projects (``PUT /models/{name}/sharing``, ``model_shares`` rows)? One read
    (:func:`~src.services.training.model_registry.owned_shares`). A strict subset of
    :func:`owned_model_names`, used ONLY to decide the ``in_use`` refusal, never whether unload runs
    (see :func:`_unload_owned_models`, which unloads every owned model, shared or not).

    A shared model is refused unless ``force=True``, and a trained one is refused even with it:
    other projects may depend on it, and the project's media is what it was trained on.
    :func:`~src.services.config_store.project_usage.model_dependents` names the projects whose
    ACTIVE detection profile uses one today.
    """
    return [
        SharedModel(
            name=live.promotion.served_name,
            trained=live.model.origin == 'trained',
            consumers=tuple(consumers),
        )
        for live, consumers in await model_registry.owned_shares(record.slug)
    ]


async def _refuse_started_models(record: ProjectRecord) -> None:
    """409 ``model_in_start_list`` when the engine loads one of the project's promoted models at start: the delete
    removes their files, and no ``force`` makes the engine start without them."""
    held = start_list_refusal(await owned_model_names(record.slug))
    if held is not None:
        raise rejection(409, 'model_in_start_list', held, project=record.slug)


async def _unload_owned_models(record: ProjectRecord) -> list[str]:
    """M5 step 4 / P3F pass-3 MA2: unload every one of this project's
    own promoted models -- private and shared alike (:func:`owned_model_names`,
    the full ownership enumeration; NOT :func:`_shared_model_users`,
    which only narrows the ``in_use`` refusal) -- from the frame engine and remove
    their model repo directories, reusing P2's own unload primitive
    (``src.services.training.model_promote.unload_promoted_model``, the
    same one ``DELETE /models/{name}`` calls) rather than reimplementing
    served model removal here. A project's own models are ALWAYS cleaned
    up on delete; ``force`` only bypasses the upfront ``in_use`` 409 for
    the shared subset, never whether this step runs.

    Collects (never swallows) failures so the caller can leave the
    record retryable instead of tombstoning a project some of whose
    models are still live in the frame engine."""
    from src.services.training.model_promote import unload_promoted_model
    from src.services.training.promote_errors import ModelNotPromotedError

    failed: list[str] = []
    for name in await owned_model_names(record.slug):
        try:
            await unload_promoted_model(name)
        except ModelNotPromotedError:
            # Already gone (e.g. a prior finish attempt's unload
            # succeeded before a later step in that same run failed) --
            # idempotent no-op, not a failure to retry.
            continue
        except Exception as exc:
            logger.warning(
                'project_delete_model_unload_failed',
                project=record.slug,
                model=name,
                error=str(exc),
                exc_info=True,
            )
            failed.append(name)
    return failed
