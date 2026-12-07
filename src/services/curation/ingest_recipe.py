"""The ingest recipe of a project: which branches the engine runs for its photos and with which
encoders.

A project's recipe (:func:`curation_recipe`): the project's ingest policy picks the branches and
the encoders are the bound project's (a workspace's PE, a library's own choice, passed in by
:func:`~src.services.curation.ingest_library_settings.with_library_settings`). The
built-in ``core`` library's recipe follows the deployment's encoder
(``OP_CORE_ENCODER``) and the request's flags (``enable_*``), resolved through the ``ingest_core``
route of :mod:`src.domain.processing_plan`: a flag that is off removes its branch from the engine
plan, so nothing is computed and nothing is stored for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.config.footprint import staged_ingest
from src.domain.processing_plan import PlanRequest, ResolvedPlan, resolve
from src.services.curation.ingest_gpu_decode import crop_embed_spec, embed_spec
from src.services.engine_inference import (
    crop_embed_spec as core_crop_embed_spec,
    frame_embed_spec as core_frame_embed_spec,
)
from src.services.library.people.face_switch import faces_on
from src.services.library.settings import LibraryValues


if TYPE_CHECKING:
    from src.domain import frame_engine_wire as wire
    from src.domain.processing_plan import Branch, RouteKey
    from src.services.core_encoder import CoreEncoder


@dataclass(frozen=True)
class IngestRecipe:
    """The route key, the encoders and the branches one ingest request runs."""

    route: RouteKey
    embed: wire.EmbedSpec
    crop_embed: wire.CropEmbedSpec
    plan: ResolvedPlan | None = None
    """The branches the request asked for; ``None`` for a workspace project (its policy decides)."""
    library_values: LibraryValues = field(default_factory=LibraryValues)
    """The settings of the library the photos go to (the defaults for a workspace, which has no faces)."""
    staged: bool = False
    """Staged ingest (``OP_STAGED_INGEST``): a library's engine plan leaves the faces and the whole-photo text out and
    its ledger rows wait ``pending`` for the ``faces`` and ``ocr`` scopes of the reprocess."""

    def runs(self, branch: Branch, *, default: bool) -> bool:
        """Whether ``branch`` runs: the plan's answer, or ``default`` when the recipe has no plan."""
        return default if self.plan is None else self.plan.runs(branch)

    def runs_faces(self) -> bool:
        """Whether the engine plan has the face branches: face recognition is on for the library (the
        deployment's switch and the library's, :func:`faces_on`) and the request did not drop them."""
        return (
            faces_on(self.library_values) and self.runs('faces', default=True) and not self.staged
        )

    def runs_text(self) -> bool:
        """Whether the engine plan has the whole-photo text branch: the request did not drop it and ingest is not staged."""
        return self.runs('ocr', default=True) and not self.staged

    def defers_faces(self) -> bool:
        """Whether the faces wait for the reprocess: staged, and the faces would have been read."""
        return self.staged and faces_on(self.library_values) and self.runs('faces', default=True)

    def defers_text(self) -> bool:
        """Whether the text waits for the reprocess: staged, and it would have been read."""
        return self.staged and self.runs('ocr', default=True)

    @property
    def models(self) -> tuple[str, ...]:
        """The Triton models of the frame and crop encoders."""
        return (self.embed.model, self.crop_embed.model)


def curation_recipe(encoder: CoreEncoder | None = None) -> IngestRecipe:
    """The recipe of every project but ``core``: branches from the project's policy; the encoders
    are ``encoder``'s for a library (its choice), PE for a workspace (``None``), so the project
    must be bound.

    Raises:
        ValueError: a library with no ``encoder`` (never the workspace encoder for one).
    """
    return IngestRecipe(
        'curation_ingest', embed_spec(encoder), crop_embed_spec(encoder), staged=staged_ingest()
    )


@dataclass(frozen=True)
class CoreFlags:
    """The per-request switches of the core ``/ingest`` routes (all on by default)."""

    detection: bool = True
    clip: bool = True
    faces: bool = True
    ocr: bool = True
    near_duplicates: bool = True
    """``detect_near_duplicates`` and not ``defer_heavy_ops``."""


def core_recipe(flags: CoreFlags, values: LibraryValues | None = None) -> IngestRecipe:
    """The recipe of a core ingest request: the deployment's encoder and the branches ``flags`` leave on.

    A face flag is dropped when face recognition is off (the deployment's switch, or the library's in
    ``values``: the route's documented behaviour);
    the candidate lookup needs the frame vector, so it is dropped with ``clip``. Every branch off is
    a valid recipe: the photo is stored (decoded, thumbnailed) with no analysis, as a library stores
    any photo.
    """
    values = LibraryValues() if values is None else values
    wanted: list[Branch] = []
    if flags.detection:
        wanted += ['detect', 'embed_crops']
    if flags.clip:
        wanted.append('embed_frame')
    if flags.faces and faces_on(values):
        wanted += ['faces', 'face_embed']
    if flags.ocr:
        wanted.append('ocr')
    if flags.near_duplicates and flags.clip:
        wanted.append('near_duplicates')
    plan = (
        resolve('ingest_core', PlanRequest(tuple(wanted)), faces_enabled=faces_on(values))
        if wanted
        else ResolvedPlan(
            'ingest_core', ()
        )  # resolve() refuses an empty plan; a bare store is valid
    )
    return IngestRecipe(
        'ingest_core',
        core_frame_embed_spec(),
        core_crop_embed_spec(),
        plan,
        values,
        staged=staged_ingest(),
    )
