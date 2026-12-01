"""Where the maintenance file is, and how to read it once.

The file is the truth (``src/domain/maintenance.py``). A missing file in a present folder is ``off``;
a missing folder (a broken mount), a file that does not parse or validate, and any read error are
errors here, and ``offline`` to every process that asks for the state (it fails closed). The module
lives in ``src/utils`` because the job runtime (``src/tasks/runtime``, a leaf layer) reads it too.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from src.config.curation_accessors import base_curation_config
from src.domain.maintenance import STATE_SUBPATH, MaintenanceFile


class MaintenanceUnreadableError(Exception):
    """The file exists (or its folder does not) but cannot be read as a ``MaintenanceFile``."""


def state_path() -> Path:
    """Where the file is for a Python service: below ``OP_STATE_DIR``."""
    return Path(base_curation_config().state_dir) / STATE_SUBPATH


def load(path: Path) -> MaintenanceFile | None:
    """The file's content now (never cached): ``None`` when it is absent from a present folder.

    Raises:
        MaintenanceUnreadableError: the folder is missing, or the file cannot be read or is not valid.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        if path.parent.is_dir():
            return None
        raise MaintenanceUnreadableError(f'{path.parent} is missing') from None
    except OSError as exc:
        raise MaintenanceUnreadableError(f'{path}: {exc}') from exc
    try:
        return MaintenanceFile.model_validate_json(data, strict=True)
    except (ValidationError, ValueError) as exc:
        raise MaintenanceUnreadableError(f'{path} is not a valid maintenance file: {exc}') from exc
