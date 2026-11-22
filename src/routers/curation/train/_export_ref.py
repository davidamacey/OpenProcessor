"""The 422 for a training request that names an export the project does not have."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.routers.curation._api_error import api_error


if TYPE_CHECKING:
    from fastapi import HTTPException

    from src.services.curation.export_support import ExportNotFoundError


def export_not_found(exc: ExportNotFoundError) -> HTTPException:
    return api_error(422, 'export_not_found', f'no export {exc} in this project')
