"""The name of an export on the wire: a ref the server resolves, never a server path."""

from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict


def _check_export_name(name: str) -> str:
    if not 1 <= len(name) <= 100 or '/' in name or '\\' in name or name in {'.', '..', 'current'}:
        msg = "an export folder name is 1 to 100 characters with no '/' and no '..'; 'current' is taken"
        raise ValueError(msg)
    return name


# One folder name below the project's exports folder: a version folder or a single-class profile folder.
ExportName = Annotated[str, AfterValidator(_check_export_name)]


class ExportRef(BaseModel):
    """One export version of the bound project.

    ``profile_name`` is ``null`` for a multi-class export (``<exports>/<export_name>``) and the
    single-class profile's name otherwise (``<exports>/<profile_name>/<export_name>``); two
    profiles can hold the same ``export_name``, so the pair is the identity.
    """

    model_config = ConfigDict(extra='forbid')

    profile_name: ExportName | None = None
    export_name: ExportName


class ExportSourceRef(ExportRef):
    """An export of any project the caller may read: ``project`` is the slug of its owner."""

    project: str
