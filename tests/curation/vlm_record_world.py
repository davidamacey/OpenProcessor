"""The record seams of the VLM class path as plain dicts, for tests of the flow around them.

``VlmWorld`` stands in for what a label batch (or an auto-label or assist chunk) reads (which ids may
be sent, the crops of the items) and writes (the opinion rows). The SQL of the selection and the
upsert are tested where they are written (``tests/db/test_vlm_work_list_plans.py``,
``tests/curation/test_vlm_record_write.py``); here the flow is under test: what is sent, what row each
answer becomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from _class_registry_fake import InMemoryRegistry

from curation.conftest import fake_photo_jpegs
from src.db.repos.photo_reads import CropSource, PhotoSource
from src.domain.fold_locks import is_locked_class
from src.services.curation.derived_files import DerivedPhoto


if TYPE_CHECKING:
    from collections.abc import Mapping

    import pytest


def item(**extra: Any) -> dict[str, Any]:
    """An item's state as the label batch reads it."""
    return {
        'class_source': 'item_proposal',
        'class_validated': False,
        'holdout': False,
        'excluded': False,
        'bbox': (0.1, 0.1, 0.5, 0.5),
        'detector_class_name': None,
        'detector_confidence': None,
        **extra,
    }


@dataclass
class VlmWorld:
    items: dict[str, dict[str, Any]]
    anything: bool = False
    """Every crop id not in ``items`` is a plain readable item (a test that names no item)."""
    written: dict[str, dict[str, Any]] = field(default_factory=dict)
    registry: InMemoryRegistry = field(default_factory=InMemoryRegistry)
    contexts: list[Any] = field(default_factory=list)
    answered_by: dict[str, tuple[str, str]] = field(default_factory=dict)
    """``{crop id: (endpoint, model)}`` of the labeler that answered it last."""

    def _locked(self, state: Mapping[str, Any]) -> bool:
        return is_locked_class(
            class_source=state['class_source'],
            class_validated=state['class_validated'],
            holdout=state['holdout'],
        )

    def _state(self, crop_id: str) -> dict[str, Any] | None:
        return self.items.get(crop_id) or (item() if self.anything else None)

    async def sendable(self, crop_ids: list[str]) -> list[str]:
        states = {c: self._state(c) for c in set(crop_ids)}
        return sorted(
            c
            for c, state in states.items()
            if state is not None and not self._locked(state) and not state['excluded']
        )

    async def read_crops(self, crop_ids: list[str]) -> dict[str, CropSource]:
        out: dict[str, CropSource] = {}
        for n, crop_id in enumerate(sorted(set(crop_ids))):
            state = self._state(crop_id)
            if state is None:
                continue
            photo = PhotoSource(n, f'img-{crop_id}', 'a/b.jpg', 1, '00', None, 10, 10)
            out[crop_id] = CropSource(
                photo, n, state['bbox'], state['detector_class_name'], state['detector_confidence']
            )
        return out

    async def write(self, ctx: Any, rows: Mapping[str, dict[str, Any]], _crops: Any) -> int:
        self.contexts.append(ctx)
        identity = ctx.labeler.identity
        self.answered_by.update(dict.fromkeys(rows, (identity.endpoint_ref, identity.model)))
        self.written.update(rows)
        return len(rows)

    def install(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        unreadable: tuple[str, ...] = (),
        with_registry: bool = True,
        empty_answers: bool = False,
    ) -> None:
        """Replace the seams. ``empty_answers``: a real ``VlmLabeler`` (a test that only watches which
        pack it was built with) answers every crop with an empty reply instead of calling a network."""
        from src.services.curation import registry_access, vlm_batch, vlm_class_batch
        from src.services.curation.assist import chunk
        from src.services.curation.assist_loop import audit
        from src.services.curation.autolabel import vlm_stage

        monkeypatch.setattr(vlm_batch, '_sendable', self.sendable)
        monkeypatch.setattr(vlm_batch, '_photo_jpegs', fake_photo_jpegs(unreadable))
        monkeypatch.setattr(
            vlm_class_batch,
            'derived_photo',
            lambda p: DerivedPhoto(p.image_id, f'/data/{p.image_id}.jpg'),
        )
        if with_registry:
            monkeypatch.setattr(registry_access, 'get_class_registry', lambda: self.registry)
        if empty_answers:
            from src.services.labeling.vlm_labeler import VlmLabeler
            from src.services.labeling.vlm_models import VlmClassPrediction

            async def empty(_self: Any, crops: list[Any], *_a: Any, **_k: Any) -> list[Any]:
                return [
                    VlmClassPrediction(img_id=c.img_id, class_name='', confidence='low')
                    for c in crops
                ]

            monkeypatch.setattr(VlmLabeler, 'label_or_propose_batch', empty)
        for module in (vlm_batch, vlm_stage, chunk, audit):
            if hasattr(module, 'read_crops'):
                monkeypatch.setattr(module, 'read_crops', self.read_crops)
            if hasattr(module, 'write_vlm_opinions'):
                monkeypatch.setattr(module, 'write_vlm_opinions', self.write)
