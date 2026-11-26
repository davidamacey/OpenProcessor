"""The ingest recipe of a project: which branches the engine runs for its photos and with which
encoders.

A project's recipe (:func:`curation_recipe`): the project's ingest policy picks the branches and
the encoders are the bound project's (a workspace's PE, a library's ``OP_CORE_ENCODER``). The
built-in ``core`` library's recipe follows the deployment's encoder
(``OP_CORE_ENCODER``) and the request's flags (``enable_*``), resolved through the ``ingest_core``
route of :mod:`src.domain.processing_plan`: a flag that is off removes its branch from the engine
plan, so nothing is computed and nothing is stored for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.domain.processing_plan import PlanRequest, ResolvedPlan, resolve
from src.services.curation.ingest_gpu_decode import crop_embed_spec, embed_spec
from src.services.engine_inference import (
    crop_embed_spec as core_crop_embed_spec,
    frame_embed_spec as core_frame_embed_spec,
)


if TYPE_CHECKING:
    from src.domain import frame_engine_wire as wire
    from src.domain.processing_plan import Branch, RouteKey


@dataclass(frozen=True)
class IngestRecipe:
    """The route key, the encoders and the branches one ingest request runs."""

    route: RouteKey
    embed: wire.EmbedSpec
    crop_embed: wire.CropEmbedSpec
    plan: ResolvedPlan | None = None
    """The branches the request asked for; ``None`` for a workspace project (its policy decides)."""

    def runs(self, branch: Branch, *, default: bool) -> bool:
        """Whether ``branch`` runs: the plan's answer, or ``default`` when the recipe has no plan."""
        return default if self.plan is None else self.plan.runs(branch)

    @property
    def models(self) -> tuple[str, ...]:
        """The Triton models of the frame and crop encoders."""
        return (self.embed.model, self.crop_embed.model)


def curation_recipe() -> IngestRecipe:
    """The recipe of every project but ``core``: branches from the project's policy; the encoders
    are the bound project's (a workspace's PE, a library's ``OP_CORE_ENCODER``), so the project
    must be bound."""
    return IngestRecipe('curation_ingest', embed_spec(), crop_embed_spec())


@dataclass(frozen=True)
class CoreFlags:
    """The per-request switches of the core ``/ingest`` routes (all on by default)."""

    detection: bool = True
    clip: bool = True
    faces: bool = True
    ocr: bool = True
    near_duplicates: bool = True
    """``detect_near_duplicates`` and not ``defer_heavy_ops``."""


def core_recipe(flags: CoreFlags) -> IngestRecipe:
    """The recipe of a core ingest request: the deployment's encoder and the branches ``flags`` leave on.

    A face flag is dropped when the deployment has faces off (the route's documented behaviour);
    the candidate lookup needs the frame vector, so it is dropped with ``clip``. Every branch off is
    a valid recipe: the photo is stored (decoded, thumbnailed) with no analysis, as a library stores
    any photo.
    """
    wanted: list[Branch] = []
    if flags.detection:
        wanted += ['detect', 'embed_crops']
    if flags.clip:
        wanted.append('embed_frame')
    if flags.faces and faces_enabled():
        wanted += ['faces', 'face_embed']
    if flags.ocr:
        wanted.append('ocr')
    if flags.near_duplicates and flags.clip:
        wanted.append('near_duplicates')
    plan = (
        resolve('ingest_core', PlanRequest(tuple(wanted)), faces_enabled=faces_enabled())
        if wanted
        else ResolvedPlan(
            'ingest_core', ()
        )  # resolve() refuses an empty plan; a bare store is valid
    )
    return IngestRecipe('ingest_core', core_frame_embed_spec(), core_crop_embed_spec(), plan)
