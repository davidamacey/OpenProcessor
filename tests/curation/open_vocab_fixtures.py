"""Shared fakes for the open-vocabulary tests: a registry that can grow, a
scriptable segmenter, an ingested image world, and a set decoder."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, cast

from _class_registry_fake import InMemoryRegistry
from _content_fake import offline_file
from PIL import Image

from curation.derived_fakes import CuttingDerivedEngine
from curation.engine_fakes import Engine
from curation.reprocess_fixtures import FakeModelServer, jpeg_bytes, make_service, servable_root
from src.clients.pe_encoder import PE_EMBEDDING_DIM
from src.config import curation_accessors
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.detection.open_vocab_set import decode_open_vocab_set
from src.services.detection.segmenter_http import SegmenterCallError


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest

    from src.services.curation.ingest import CurationIngestService
    from src.services.detection.segmenter_http import SegmentPrompt

BOX = (0.1, 0.2, 0.3, 0.5)
POLY = ((0.1, 0.2), (0.3, 0.2), (0.3, 0.5))


class _Entry:
    def __init__(self, class_id: int, class_name: str) -> None:
        self.class_id, self.class_name, self.deprecated = class_id, class_name, False


class _File:
    def __init__(self, classes: list[_Entry]) -> None:
        self.classes = classes


class StatefulRegistry(InMemoryRegistry):
    """A class registry document that remembers which classes were added after the seed."""

    def __init__(self, seed: tuple[str, ...] = ('gadget',)) -> None:
        super().__init__(None, list(seed))
        self._seeded = len(seed)

    @property
    def entries(self) -> list[Any]:
        return self.load().classes

    @property
    def added(self) -> list[str]:
        return [c.class_name for c in self.load().classes][self._seeded :]


class FakeSegmenter:
    """Implements ``SegmentImage``; records every call (one per image, with all its prompts), can be
    taken down."""

    def __init__(self) -> None:
        self.by_prompt: dict[str, list[RegionCandidate]] = {}
        self.default: list[RegionCandidate] | None = None
        self.calls: list[dict[str, Any]] = []
        self.down = False

    async def __call__(
        self,
        jpeg: bytes,
        prompts: Sequence[SegmentPrompt],
        *,
        return_masks: bool,
    ) -> list[list[RegionCandidate]]:
        self.calls.append(
            {
                'prompts': [p.text for p in prompts],
                'specs': list(prompts),
                'return_masks': return_masks,
                'size': Image.open(io.BytesIO(jpeg)).size,
            }
        )
        if self.down:
            raise SegmenterCallError('segmenter call failed: down')
        return [list(self.by_prompt.get(p.text, self.default or [])) for p in prompts]

    @property
    def prompts(self) -> list[str]:
        return [text for c in self.calls for text in c['prompts']]


def cand(box: tuple[float, float, float, float] = BOX, score: float = 0.9) -> RegionCandidate:
    return RegionCandidate(bbox_norm=box, score=score, source='sam3', mask_polygon=POLY)


async def mark_open_vocab_pending(image_ids: list[str], ov: Any, revision: int) -> None:
    """The ``open_vocab`` ledger entry of each photo as ``pending``, written as the ingest-time
    opt-in writes it (``open_vocab_ingest._mark_pending``), for the bound project."""
    from src.config.project_context import current_project_id
    from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
    from src.db.repos.photos import photo_keys_by_image_id
    from src.db.session import async_session_factory, project_tx
    from src.services.curation.open_vocab_run import open_vocab_origin

    origin = open_vocab_origin(ov, revision)
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await photo_keys_by_image_id(session, project, image_ids)
        analyser = await get_or_create_analyser(
            session,
            kind='open_vocab',
            name=origin.set_name,
            version=origin.revision,
            params=origin.params,
        )
        await record_ledger(
            session,
            project,
            [LedgerEntry(key, 'open_vocab', analyser, 'pending') for key in keys.values()],
        )


def make_set(**kw: Any) -> Any:
    body: dict[str, Any] = {
        'targets': [{'prompt': 'traffic cone', 'class_name': 'cone'}],
        'max_enabled_targets': 8,
    }
    body.update(kw)
    return decode_open_vocab_set('street', body)


async def ingested_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int] = (400, 300), n: int = 1
) -> tuple[CurationIngestService, list[str]]:
    """``n`` ingested images (no detections, so no items) in a fake project."""
    root = servable_root(tmp_path, monkeypatch)
    monkeypatch.setenv('OP_SOURCE_ROOT', str(root))
    curation_accessors.base_curation_config.cache_clear()
    service = make_service(FakeModelServer([]))
    # ingest stores the engine's whole-frame vector in the record's vector table, which is as wide as
    # the encoder; the engine fake answers 3 values unless told otherwise
    embed_dim = PE_EMBEDDING_DIM
    cast('Engine', service.frame_engine).embed_dim = embed_dim
    ids = []
    for i in range(n):
        path = root / f'{i}.jpg'
        path.write_bytes(jpeg_bytes(size, seed=i))
        res = await service.ingest_one(offline_file(path.read_bytes()), str(path))
        assert res.status == 'success'
        ids.append(res.image_id)
    engine = Engine('ok', {})
    engine.read_sizes = True
    engine.embed_dim = embed_dim
    service.frame_engine = engine
    install_cutting_engine(tmp_path, monkeypatch)
    return service, ids


def install_cutting_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CuttingDerivedEngine:
    """The engine of a cut on a miss, writing the derived files of a real store under ``tmp_path``."""
    from src.app.resources import AppResources
    from src.services.curation import derived_files

    store = tmp_path / 'store'
    store.mkdir(exist_ok=True)
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store}')
    cutting = CuttingDerivedEngine(store)
    monkeypatch.setattr(derived_files, 'call_engine', cutting)
    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())
    return cutting
