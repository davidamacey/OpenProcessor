"""The ingest recipe of a project: which branches the engine runs for its photos and with which
encoders.

A project's recipe (:func:`curation_recipe`) follows its processing choice
(:mod:`src.domain.processing_choice`), narrowed by the request when the request says so; the
encoders are the bound project's (a workspace's PE, a library's own choice, the built-in ``core``
library's the install's ``OP_CORE_ENCODER``). The recipe is always given to the service: every
caller builds it through :func:`~src.services.curation.ingest_library_settings.project_recipe`,
which reads the stored choice once. The engine branches come from the choice
(:func:`~src.domain.processing_choice.ingest_plan`); the stages that gate Python steps instead
(``region``, ``clustering``, ``near_duplicates``, ``previews``) are read with :meth:`IngestRecipe.stage`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.config.footprint import staged_ingest
from src.domain.processing_choice import ingest_plan
from src.services.curation.ingest_gpu_decode import crop_embed_spec, embed_spec
from src.services.library.people.face_switch import faces_on
from src.services.library.settings import LibraryValues


if TYPE_CHECKING:
    from src.domain import frame_engine_wire as wire
    from src.domain.processing_choice import ProcessingChoice, ProcessingStage
    from src.domain.processing_plan import Branch, ResolvedPlan, RouteKey
    from src.services.core_encoder import CoreEncoder


@dataclass(frozen=True)
class IngestRecipe:
    """The encoders and the stages one ingest request runs."""

    embed: wire.EmbedSpec
    crop_embed: wire.CropEmbedSpec
    choice: ProcessingChoice
    """The stages the request runs: the project's choice, narrowed by the request."""
    library_values: LibraryValues = field(default_factory=LibraryValues)
    """The settings of the library the photos go to (the defaults for a workspace, which has no faces)."""
    staged: bool = False
    """Staged ingest (``OP_STAGED_INGEST``): a library's engine plan leaves the faces and the whole-photo text out and
    its ledger rows wait ``pending`` for the ``faces`` and ``ocr`` scopes of the reprocess."""

    @property
    def plan(self) -> ResolvedPlan:
        """The engine branches of the choice (empty for a bare store: decode, thumbnail, metadata)."""
        return ingest_plan(self.choice)

    @property
    def route(self) -> RouteKey:
        return self.plan.route

    def runs(self, branch: Branch) -> bool:
        """Whether the engine plan has ``branch`` (``region``, ``near_duplicates`` are never engine branches here)."""
        return self.plan.runs(branch)

    def stage(self, stage: ProcessingStage) -> bool:
        """Whether the request runs ``stage``: the one question for the steps that are not engine branches."""
        return self.choice.runs(stage)

    def runs_faces(self) -> bool:
        """Whether the engine plan has the face branches: face recognition is on for the library (the
        deployment's switch and the library's, :func:`faces_on`) and the request did not drop them."""
        return faces_on(self.library_values) and self.runs('faces') and not self.staged

    def runs_face_traits(self) -> bool:
        """Whether a workspace's engine plan has the faces for its filters (``faces`` and ``expressions``, no vectors):
        the project stored the stage ``face_traits`` and the server has faces on, checked again here as
        :meth:`runs_faces` does, so a recipe built before the ceiling went off sends no face branch.
        Staged ingest does not defer it: a workspace has no reprocess for faces."""
        return self.choice.kind == 'workspace' and self.stage('face_traits') and faces_enabled()

    def runs_text(self) -> bool:
        """Whether the engine plan has the whole-photo text branch: the request did not drop it and ingest is not staged."""
        return self.runs('ocr') and not self.staged

    def defers_faces(self) -> bool:
        """Whether the faces wait for the reprocess: staged, and the faces would have been read."""
        return self.staged and faces_on(self.library_values) and self.runs('faces')

    def defers_text(self) -> bool:
        """Whether the text waits for the reprocess: staged, and it would have been read."""
        return self.staged and self.runs('ocr')

    @property
    def models(self) -> tuple[str, ...]:
        """The served models of the frame and crop encoders."""
        return (self.embed.model, self.crop_embed.model)


def curation_recipe(
    encoder: CoreEncoder | None,
    choice: ProcessingChoice,
    library_values: LibraryValues | None = None,
) -> IngestRecipe:
    """The recipe of a project under ``choice``: the encoders are ``encoder``'s for a library (its
    choice), PE for a workspace (``None``), so the project must be bound.

    Raises:
        ValueError: a library with no ``encoder`` (never the workspace encoder for one).
    """
    return IngestRecipe(
        embed_spec(encoder),
        crop_embed_spec(encoder),
        choice,
        LibraryValues() if library_values is None else library_values,
        staged=staged_ingest(),
    )
