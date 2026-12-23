"""What one import run carries: pinned, serializable inputs plus the
process-local ingest service a worker rebuilds."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from src.services.curation.dataset_import.mapping import ResolvedMapping
    from src.services.curation.dataset_import.options import DatasetImportOptions
    from src.services.curation.dataset_import.prepare import PinnedProfile
    from src.services.curation.dataset_import.rows import Ledger
    from src.services.curation.ingest import CurationIngestService


@dataclass
class ImportContext:
    import_id: str
    options: DatasetImportOptions
    resolved: ResolvedMapping
    profile: PinnedProfile | None
    parents: str
    source_sha: str
    source_format: str
    source_root: Path
    service: CurationIngestService
    upload_root: Path
    export_root: Path | None
    freeze_test: bool
    ledger: Ledger
    stem_resolutions: dict[str, Any] = field(default_factory=dict)
    """OpenProcessor-export stems resolved to existing docs (per chunk)."""
    seen_images: dict[str, dict[str, Any]] = field(default_factory=dict)
    """imohash -> the image this run already indexed (search may not see it yet)."""
    enqueue_pending: Callable[[list[str]], Awaitable[None]] | None = None
    """Records image wire ids as near-duplicate pending rows (reason ``added``); awaited once per
    chunk for the photos that already existed and gained items (``index_items`` marks new photos
    and their items itself)."""
    operation_id: uuid.UUID | None = None
    """The import's label operation, once opened (:func:`~.record_write.ensure_operation`)."""
    operation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    """Held while the operation is opened: the images of a chunk are imported several at a time."""
    added_to_existing: set[str] = field(default_factory=set)
    """Wire ids of photos the project already held that this chunk added items to."""
    after_chunk: Callable[[int], Awaitable[None]] | None = None
    """Test hook: awaited after each finished chunk (crash injection)."""

    @property
    def negative_for(self) -> list[str]:
        """The class names a reviewed negative frame is negative for: every
        mapped item class and every mapped region class (the profile's name
        for it when one is active)."""
        names: set[str] = set()
        for dataset_class, target in self.resolved.targets.items():
            if target.kind == 'item' and target.class_name:
                names.add(target.class_name)
            elif target.kind == 'region':
                names.add((self.profile.region_class_name if self.profile else '') or dataset_class)
        return sorted(names)

    @property
    def writer(self) -> str:
        return f'import:{self.import_id}'

    @property
    def uses_detector(self) -> bool:
        has_region = any(t.kind == 'region' for t in self.resolved.targets.values())
        return self.options.processing == 'propose' or (has_region and self.parents == 'detect')


__all__ = ['ImportContext']
