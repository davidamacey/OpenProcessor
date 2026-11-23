"""The target of a send to an existing project (ruling K5): a workspace project that is active.

A project-to-project combine always makes its own target and never reads this module. A send
(:mod:`src.services.library.send_to_project`) either makes a new target through the combine's own
claim or names an existing one, and the existing one must be a workspace project that is ``active``:
never a library, ``deleting``, ``archived`` or ``failed``. A project still ``building`` is accepted
only when an earlier part of a send claimed it (``origin.kind`` ``send``): the job of this part waits
until that part's job has made it active (ruling K5c).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.projects import is_valid_slug
from src.services.projects.combine.models import CombineIssue
from src.services.projects.registry import get_project_registry
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord
    from src.schemas.curation.config_common import ErrorCode

SEND_ORIGIN = 'send'
"""``origin.kind`` of a project a send claimed: its first part's job is building it."""

_REFUSED_STATUS: dict[str, tuple[ErrorCode, str]] = {
    'building': ('project_building', 'is still being created'),
    'deleting': ('project_deleting', 'is being deleted'),
    'archived': ('project_archived', 'is archived'),
    'failed': ('project_failed', 'failed to build'),
}


def slug_problem(slug: str, *, taken: bool, retired: bool) -> CombineIssue | None:
    """The issue a slug for a NEW project raises, or ``None`` when it can be used. One rule for the
    combine preview and the send."""
    if not is_valid_slug(slug):
        return CombineIssue(code='slug_invalid', message=f"'{slug}' is not a valid slug")
    if taken or retired:
        return CombineIssue(
            code='slug_retired' if retired else 'slug_taken', message=f"'{slug}' cannot be used"
        )
    return None


async def require_existing_target(slug: str) -> ProjectRecord:
    """The record of the project a send adds to.

    Raises:
        RequestRejectedError: 404 ``project_not_found``; 409 ``project_building``,
            ``project_deleting``, ``project_archived`` or ``project_failed``; 422
            ``validation_failed`` with ``reason`` ``target_is_library`` for a library.
    """
    record = await get_project_registry().lookup(slug) if is_valid_slug(slug) else None
    if record is None:
        raise rejection(404, 'project_not_found', f"no project named '{slug}'", project=slug)
    if record.kind != 'workspace':
        raise rejection(
            422,
            'validation_failed',
            f"'{slug}' is a library: photos are sent to a labelling project",
            project=slug,
            reason='target_is_library',
        )
    made_by_send = record.status == 'building' and (record.origin or {}).get('kind') == SEND_ORIGIN
    refused = None if made_by_send else _REFUSED_STATUS.get(record.status)
    if refused is not None:
        code, words = refused
        raise rejection(409, code, f"project '{slug}' {words}", project=slug)
    return record


__all__ = ['require_existing_target', 'slug_problem']
