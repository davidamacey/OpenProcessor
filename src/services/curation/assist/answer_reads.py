"""The assist answers a run left on the record, read back by the run that wrote them.

The loop writes each node's answers under a run id of its own (:func:`~src.services.curation.assist_loop.evaluate.slot_run_id`);
a resumed node asks which of its items already carry one, so an answer whose log line was lost is
not paid for twice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos.assist_answers import stored_answers
from src.db.repos.items import item_keys_by_crop_id
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence


async def class_names_of_run(ids: Sequence[str], run_id: uuid.UUID) -> dict[str, str | None]:
    """``{crop_id: class name or None}`` of the ``ids`` whose stored assist answer belongs to
    ``run_id`` (``None``: the answer named no class). An item with no answer, or one of another run,
    is absent. The ids become keys once; the answers are read by key in one statement."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, ids)
        stored = await stored_answers(session, keys.values())
    return {
        crop_id: stored[key].class_name
        for crop_id, key in keys.items()
        if key in stored and stored[key].run_id == run_id
    }


__all__ = ['class_names_of_run']
