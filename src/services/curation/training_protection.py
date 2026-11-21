"""Photos a trained model of the project was trained on are protected (lane S8c).

``protected_by_models`` answers for a set of photos (the callers that delete or re-detect ask it);
``refuse_protected_undo`` is the import undo's whole-import check. A database error propagates:
an unreadable state is never "not protected" (fail closed).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.config.project_context import current_project
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.training_protection import models_protecting, models_protecting_import
from src.db.session import async_session_factory, project_tx
from src.services.config_store.bound_project import bound_project_id
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_PROTECTION_IDS = 1_000
_NAMED = 3


async def protected_by_models(
    session: AsyncSession, project_id: uuid.UUID, image_ids: Sequence[str]
) -> dict[str, str]:
    """The ``image_ids`` a trained model of the project saw, each with the oldest such model's
    name. At most ``MAX_PROTECTION_IDS`` ids per call: callers loop in chunks."""
    if len(image_ids) > MAX_PROTECTION_IDS:
        msg = f'at most {MAX_PROTECTION_IDS} image ids per call, got {len(image_ids)}'
        raise ValueError(msg)
    keys = await photo_keys_by_image_id(session, project_id, image_ids)
    protecting = await models_protecting(session, project_id, sorted(keys.values()))
    return {image_id: protecting[key] for image_id, key in keys.items() if key in protecting}


def protection_sentence(model_names: Sequence[str]) -> str:
    """The sentence a refusal shows: which models, and what to do."""
    if len(model_names) == 1:
        return (
            f'These photos were used to train the model "{model_names[0]}". '
            'Delete the model first if you mean to remove them.'
        )
    shown = ', '.join(f'"{n}"' for n in model_names[:_NAMED])
    more = len(model_names) - _NAMED
    listed = f'{shown} and {more} more' if more > 0 else shown
    return (
        f'These photos were used to train the models {listed}. '
        'Delete the models first if you mean to remove them.'
    )


async def refuse_protected_undo(import_id: str) -> None:
    """Raise the 409 ``protected_by_model`` when a trained model of the bound project saw any photo
    of the import. One read before the undo's first page, so nothing is half undone."""
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        names = await models_protecting_import(session, project, uuid.UUID(import_id))
    if names:
        raise rejection(
            409,
            'protected_by_model',
            protection_sentence(names),
            project=current_project().record.slug,
            import_id=import_id,
        )
