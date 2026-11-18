"""A fake engine and store layout for the tests of derived files and the picture routes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.clients.frame_engine import EngineAnswer
from src.domain import derived_keys, frame_engine_wire as wire


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.content_ref import PhotoFile
    from src.services.curation.ingest_gpu_decode import EngineFailure

IMAGE_ID = 'ab' * 16
PROJECT_KEY = 12
BOX = (0.1, 0.2, 0.5, 0.6)
JPEG = b'\xff\xd8jpeg'


def derived_folder(store: Path, kind: str, image_id: str = IMAGE_ID) -> Path:
    folder = store / 'projects' / str(PROJECT_KEY) / 'derived' / kind / image_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def put_derived(store: Path, kind: str, name: str, image_id: str = IMAGE_ID) -> Path:
    """A derived file that is already in the store."""
    path = derived_folder(store, kind, image_id) / name
    path.write_bytes(b'\xff\xd8here')
    return path


@dataclass
class FakeDerivedEngine:
    """Stands in for ``call_engine``: records each call and writes the files it was asked for."""

    store: Path
    calls: list[dict[str, Any]] = field(default_factory=list)
    failure: EngineFailure | None = None
    skip_writes: bool = False

    async def __call__(
        self,
        pool: object,
        photo: PhotoFile,
        plan: wire.EnginePlan,
        boxes: object = None,
        *,
        caller: str,
        derived: wire.DerivedSpec,
    ) -> EngineAnswer | EngineFailure:
        self.calls.append({'photo': photo, 'plan': plan, 'derived': derived, 'caller': caller})
        if self.failure is not None:
            return self.failure
        names = [c.name for c in derived.cuts] + [
            derived_keys.rendition_file_name(r) for r in derived.renditions
        ]
        for cut in derived.cuts:
            self._write('crops', cut.name, derived.image_id)
        for rendition in derived.renditions:
            self._write('thumbs', derived_keys.rendition_file_name(rendition), derived.image_id)
        shown = [] if self.skip_writes else [n.encode() for n in names]
        return EngineAnswer(wire.STATUS_OK, 'gpu', {}, {wire.DERIVED_NAMES: shown})

    def _write(self, kind: str, name: str, image_id: str) -> None:
        if not self.skip_writes:
            (derived_folder(self.store, kind, image_id) / name).write_bytes(JPEG)
