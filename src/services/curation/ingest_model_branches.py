"""The branches of an ingest plan whose models load on first use (``pose``, ``obb``, ``classify``): their specs, which
boxes the plan then has, and what their answers give the items.

The engine's crop list is the detectors' boxes, then the pose model's, then the rotated boxes' upright bounds
(:data:`~src.services.curation.ingest_box_models.BOX_MODEL_STAGES`); the classifier answers one row per crop row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.services.curation.ingest_box_models import BOX_MODEL_STAGES
from src.services.curation.ingest_classify_items import classifications
from src.services.curation.ingest_obb_items import obb_items, obb_origin
from src.services.curation.ingest_pose_items import pose_items, pose_origin


if TYPE_CHECKING:
    from src.domain import frame_engine_wire as wire
    from src.services.curation.ingest_box_models import BoxModelOrigin
    from src.services.curation.ingest_recipe import IngestRecipe
    from src.services.curation.item_doc import DetectedItem


@dataclass(frozen=True)
class StageSpecs:
    """The specs of the models of the stages that load on first use, ``None`` for a stage the choice does not
    run."""

    pose: wire.PoseSpec | None
    obb: wire.ObbSpec | None
    classify: wire.CropClassifySpec | None


def check_stage_specs(recipe: IngestRecipe, specs: StageSpecs) -> None:
    """A plan carries a stage's spec exactly when the choice runs the stage.

    Raises:
        ValueError: a spec is missing, or one is given that the choice does not run.
    """
    given: tuple[tuple[str, wire.EngineBranch, object], ...] = (
        ('pose', 'pose', specs.pose),
        ('obb', 'obb', specs.obb),
        ('classify', 'classify_crops', specs.classify),
    )
    for name, branch, spec in given:
        if recipe.runs(branch) != (spec is not None):
            raise ValueError(f'the {name} stage and its model spec go together')


def box_branches(recipe: IngestRecipe) -> list[wire.EngineBranch]:
    """The branches of the models of their own that find boxes, in the order of their crop rows."""
    return [stage for stage in BOX_MODEL_STAGES if recipe.runs(stage)]


def cuts_crops(recipe: IngestRecipe) -> bool:
    """Whether the plan has boxes to cut: a detector's, or a box model's."""
    return recipe.runs('detect') or bool(box_branches(recipe))


def box_model_items(
    out: dict[str, Any], specs: StageSpecs, width: int, height: int, *, det_source: int
) -> tuple[list[DetectedItem], tuple[BoxModelOrigin, ...]]:
    """The items of the box models, in the order of their crop rows, and those models.

    Raises:
        ValueError: a model's outputs do not have one row each per box.
    """
    items: list[DetectedItem] = []
    origins: list[BoxModelOrigin] = []
    if specs.pose is not None:
        items += pose_items(out, specs.pose, width, height, det_source=det_source)
        origins.append(pose_origin(specs.pose))
    if specs.obb is not None:
        items += obb_items(out, specs.obb, width, height, det_source=det_source)
        origins.append(obb_origin(specs.obb))
    return items, tuple(origins)


def classify_items(
    out: dict[str, Any], spec: wire.CropClassifySpec | None, items: list[DetectedItem], n: int
) -> None:
    """Give each item the classifier's answer for its crop row, ``n`` of them.

    Raises:
        ValueError: the answer is not one row per box, or names a class the model has no name for.
    """
    if spec is None:
        return
    for item, answered in zip(items, classifications(out, spec, n), strict=True):
        item.classification = answered


__all__ = [
    'StageSpecs',
    'box_branches',
    'box_model_items',
    'check_stage_specs',
    'classify_items',
    'cuts_crops',
]
