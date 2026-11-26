"""The evaluator's own copy of the exports a bake-off job names by store key.

With a bucket the API gives the job the key of each eval export (``datasets[].store_key``) and of the
quantize calibration export (``quantize.calib_store_key``) and downloads nothing. The evaluator
downloads each export once into a scratch folder it owns (``ScratchFolder``), points the job's
``path`` / ``calib_dataset`` at it, and removes the folders when the job ends, whatever way it ends
(a failed or cancelled job included). The volume's free space is checked first against the export's
listed size. A job that names paths (a folder store, an external set) is left as it is.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any

from src.clients.storage.roots import build_rooted_store
from src.clients.storage.scratch import ScratchFolder, require_free_space
from src.config.storage import storage_root_paths


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def local_exports(
    job_id: str, datasets: list[dict[str, Any]], quant: dict[str, Any]
) -> Iterator[None]:
    """Give every dataset and the quantize block of the job a local folder for the block.

    Rewrites ``path`` of each dataset that has a ``store_key``, and ``calib_dataset`` when
    ``calib_store_key`` is set, to the downloaded folder. The same export is downloaded once.

    Raises:
        ScratchSpaceError: the scratch volume lacks the room for an export (nothing is downloaded).
        FileNotFoundError: the bucket holds nothing under a key.
    """
    named = [d for d in datasets if d.get('store_key')]
    if not named and not quant.get('calib_store_key'):
        yield
        return
    store = build_rooted_store(storage_root_paths())
    with ExitStack() as stack:
        folders: dict[str, Path] = {}

        def local(key: str) -> str:
            if key not in folders:
                scratch = stack.enter_context(ScratchFolder(f'bakeoff-{job_id}-{len(folders)}'))
                require_free_space(scratch.path, store.tree_size(key))
                store.fetch_tree(key, scratch.path)
                folders[key] = scratch.path
            return str(folders[key])

        for dataset in named:
            dataset['path'] = local(dataset['store_key'])
        if quant.get('calib_store_key'):
            quant['calib_dataset'] = local(quant['calib_store_key'])
        yield
