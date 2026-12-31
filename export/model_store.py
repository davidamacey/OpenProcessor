"""Where the export scripts read the publishers' files and a supplied detector.

With ``OP_MODEL_STORE_DIR`` set, compose mounts that host folder's ``pytorch_models`` read-only at ``MOUNT``:
the files are read there, and nothing is downloaded or written. Unset, they are in ``pytorch_models`` itself,
where a missing publisher file is downloaded once. What the product writes (uploaded weights, ``video/``)
stays in ``pytorch_models`` either way.
"""

from __future__ import annotations

import os
from pathlib import Path


STORE = os.environ.get('OP_MODEL_STORE_DIR', '')
MOUNT = Path('/app/model_sources')
SOURCE_DIR = MOUNT if STORE else Path('/app/pytorch_models')


def read_only(folder: Path) -> bool:
    """Whether ``folder`` is there and takes no file, as a read-only mount does not."""
    return folder.is_dir() and not os.access(folder, os.W_OK)


def shown(path: Path) -> str:
    """``path`` as a person finds it: its place in the model store on the host when it lies in the mount."""
    if STORE and path.is_relative_to(MOUNT):
        return str(Path(STORE, 'pytorch_models', path.relative_to(MOUNT)))
    return str(path)
