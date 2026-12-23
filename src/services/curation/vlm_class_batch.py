"""The VLM class answer of a batch of items, from crops to opinion rows.

Shared by the label batch, the auto-label VLM stage and the assist runs so there is one class path:
the crops of a chunk of items (:func:`chunk_crops`) and the opinion row each prediction becomes
(:func:`opinions_from_predictions`). The rows are written by
:func:`~src.services.curation.vlm_record_write.write_vlm_opinions`: an answer is an opinion, and the
fold ranks it below a person's decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.services.curation.image_serving import derived_photo
from src.services.curation.vlm_rows import prediction_opinion
from src.services.events.publish import apublish_crops_classified


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.db.repos.photo_reads import CropSource
    from src.services.labeling.vlm_models import ConfidenceLevel, ItemCrop, VlmClassPrediction


logger = get_logger(__name__)


class ChunkResult(NamedTuple):
    """One chunk's outcome. ``failed``: crops whose VLM request or reply failed;
    ``unreadable``: selected crops whose image could not be read, so the VLM never
    saw them."""

    predicted: int
    updated: int
    proposals: list[dict[str, Any]]
    failed: int = 0
    unreadable: int = 0


@dataclass
class VlmContext:
    """The labeler and the class vocabulary one VLM run uses."""

    labeler: Any
    class_names: list[str]
    name_to_id: dict[str, int]
    class_catalog: Any
    pack_stamp: str
    force_fit_bypass: dict[str, int]

    def resolve_class_name(
        self, raw: str, *, confidence: ConfidenceLevel | None = None
    ) -> str | None:
        """Map a VLM reply to a registry class name (or None). Skips fuzzy/synonym
        resolution when ``confidence='low'`` -- see
        :func:`src.services.labeling.vlm_class_names.resolve_class_name`."""
        from src.services.labeling.vlm_class_names import resolve_class_name

        if confidence == 'low':
            self.force_fit_bypass['low_conf_skipped'] += 1
        else:
            self.force_fit_bypass['attempted'] += 1
        return resolve_class_name(raw, self.name_to_id, confidence=confidence)


async def class_context(labeler: Any, *, revision: int | None) -> VlmContext:
    """The class vocabulary and prompt catalog of the bound project's registry, with
    ``labeler`` (called directly: no HTTP hop)."""
    from src.services.curation.region_class import item_classes
    from src.services.curation.registry_access import current_registry
    from src.services.labeling.vlm_class_names import format_class_catalog
    from src.services.labeling.vlm_prompts import prompt_pack_stamp

    labelable = item_classes((await current_registry()).classes)
    # Render the registry as a grouped+described catalog so the VLM's prompt tells it what
    # each cryptic slug means visually -- a big quality lift over the bare CSV.
    class_dicts = [
        {'class_name': c.class_name, 'group': getattr(c, 'group', None)} for c in labelable
    ]
    return VlmContext(
        labeler=labeler,
        class_names=[c.class_name for c in labelable],
        name_to_id={c.class_name: c.class_id for c in labelable},
        class_catalog=format_class_catalog(class_dicts, labeler._pack),
        pack_stamp=prompt_pack_stamp(labeler._pack, revision=revision),
        # How many crops bypass the synonym/fuzzy force-fit because the VLM's confidence is
        # low: those route straight to the raw-label cluster pipeline.
        force_fit_bypass={'low_conf_skipped': 0, 'attempted': 0},
    )


async def chunk_crops(crops: Mapping[str, CropSource], ctx: VlmContext) -> list[ItemCrop]:
    """The VLM crops of the items ``crops`` (:func:`~src.services.curation.vlm_record_write.read_crops`):
    one derived-file call per photo. A crop whose root is unreachable or whose JPEG is missing is
    left out; the caller counts it as unreadable."""
    from src.services.curation.vlm_batch import CropRequest, vlm_crop_jpegs
    from src.services.labeling.detector_hint import hinted_crop

    requests: list[CropRequest] = []
    for crop_id, crop in crops.items():
        try:
            photo = derived_photo(crop.photo)
        except RequestRejectedError:
            logger.warning('vlm_crop_root_unreachable', crop_id=crop_id)
            continue
        requests.append(CropRequest(crop_id, photo, crop.bbox))
    jpegs = await vlm_crop_jpegs(requests, at_most=ctx.labeler.crop_max_side)
    return [
        hinted_crop(
            r.key,
            jpegs[r.key],
            {
                'detector_class_name': crops[r.key].detector_class_name,
                'detector_confidence': crops[r.key].detector_confidence,
            },
            ctx.labeler._pack,
        )
        for r in requests
        if r.key in jpegs
    ]


def opinions_from_predictions(
    preds: Sequence[VlmClassPrediction], ctx: VlmContext
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """The opinion row per answered crop id, and the new-class proposals."""
    rows: dict[str, dict[str, Any]] = {}
    proposals: list[dict[str, Any]] = []
    for p in preds:
        row, proposal = prediction_opinion(
            p, name_to_id=ctx.name_to_id, resolve=ctx.resolve_class_name
        )
        if row is None:
            continue
        rows[p.img_id] = row
        if proposal is not None:
            proposals.append(proposal)
    return rows, proposals


async def publish_classified(updates_by_id: dict[str, dict[str, Any]]) -> None:
    """Live UI updates per written crop, in one transaction."""
    await apublish_crops_classified(
        [
            {
                'crop_id': str(raw_id),
                'class_id': doc.get('class_id'),
                'class_name': doc.get('class_name'),
                'class_source': doc.get('class_source', ''),
            }
            for raw_id, doc in updates_by_id.items()
            if 'class_source' in doc  # an empty answer did not change the class
        ]
    )


__all__ = [
    'ChunkResult',
    'VlmContext',
    'chunk_crops',
    'class_context',
    'opinions_from_predictions',
    'publish_classified',
]
