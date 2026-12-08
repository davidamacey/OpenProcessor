"""How many of a dataset's images the project already holds, for the preview.

Content, not path: a photo carries no path on the record. The front fingerprints the files (the
same call the import makes), and the lookup is the ingest's own: one read of ``photos`` by SHA-256
and one by the ids the other files would take, each by a unique index. A file the front cannot
read is not counted; the import reports it as a rejected image.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from src.clients import photo_path, photo_path_errors
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import ContentRef
from src.services.curation.dataset_import.scan import front_keys
from src.services.curation.ingest_dedup import resolve_stored_contents


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


async def count_already_stored(images: Sequence[Path]) -> int:
    """The images whose exact bytes a photo of the bound project already holds."""
    keyed = await asyncio.to_thread(front_keys, list(images))
    if not keyed:
        return 0
    try:
        answers = await photo_path.get_photo_path_client().fingerprint([key for _, key in keyed])
    except photo_path_errors.PhotoPathUnavailableError as exc:
        raise EngineUnavailableError(str(exc)) from exc
    contents = [a for a in answers if isinstance(a, ContentRef)]
    resolved = await resolve_stored_contents(contents)
    return sum(1 for r in resolved if r.existing is not None)
