"""The explicit-unload marker and the HTTP promote path's address.

Split out of :mod:`src.services.training.triton_promote`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


# The model repository is src/config/model_repo.py (``OP_MODEL_REPO``), read at construction time so
# a deployment overlay that mounts it elsewhere (some mount it at /models) is honoured.

# The engine has no HTTP model server: promoted models are loaded through its repository calls. This
# address is what the HTTP promote path of lane v8-py-cutover still dials until that path is deleted; no
# setting names it any more.
DEFAULT_TRITON_HTTP_URL = 'http://frame-engine:8000'


def resolve_triton_http_url() -> str:
    """The address the HTTP promote path dials (:data:`DEFAULT_TRITON_HTTP_URL`)."""
    return DEFAULT_TRITON_HTTP_URL


#: Dropped in a promoted model's repo directory by ``POST /models/{name}/unload``
#: (which keeps the files): the periodic reload must not undo that unload. A
#: promote, an explicit load and an explicit reload clear it.
UNLOADED_MARKER = 'unloaded.marker'


def set_explicitly_unloaded(model_dir: Path, unloaded: bool) -> None:
    """Record (or clear) that an operator unloaded the model in ``model_dir``. Only promoted
    models are ever reloaded, so a marker on any other directory is never read."""
    marker = model_dir / UNLOADED_MARKER
    if unloaded:
        if model_dir.is_dir():
            marker.touch()
    else:
        marker.unlink(missing_ok=True)
