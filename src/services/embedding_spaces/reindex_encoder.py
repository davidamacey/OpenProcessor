"""The encoder side of the re-index job: one decode per photo through the reprocess decode path.

``encode`` groups the documents by their photo (the record gave each its stored key and content) and
calls the reprocess embed path (``reprocess_embed._target_vectors``: the frame engine decodes the
photo by its stored key and embeds its boxes), so there is no second engine client and no second decode. The job binds no
project, so the engine specs come from the space's own catalogue version. Only the models the project's kind serves can be built
here (a workspace's PE encoders, a library's chosen encoders: the frame encoder for a frame space, the crop encoder
for an item or box space); a space of any other model is refused (fail closed) until its encoder is registered.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from src.db.repos import embedding_spaces as repo, photo_state
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EncoderBuild, Target, image_input_size, require_encoder
from src.services.core_encoder import use_of_version
from src.services.curation.reprocess_embed import _target_vectors, new_image_gate
from src.services.curation.reprocess_gpu_embed import EmbedSpecs
from src.services.embedding_spaces.encoder_guard import bound_remedy, served_build_for
from src.services.embedding_spaces.reindex import DocRef, Encoder
from src.services.engine_inference import crop_spec_of, embed_spec_of
from src.services.library.encoder_choice import chosen_encoder
from src.utils.task_group import run_all
from src.utils.vectors import float_list


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute


def _specs_of(version: repo.ModelVersionRow, target: Target) -> EmbedSpecs:
    """The engine spec of the encoder that makes the vectors of a ``target`` space of ``version``:
    the version's own catalogue row, not the bound project's (the job binds none)."""
    if target is Target.FRAME:
        return EmbedSpecs(
            frame=embed_spec_of(use_of_version(version.model_key, version.version, 'frame'))
        )
    return EmbedSpecs(crop=crop_spec_of(use_of_version(version.model_key, version.version, 'crop')))


class ReindexEncoder(Encoder):
    """``gpu`` is the frame-engine route; each document carries the photo the engine reads."""

    def __init__(self, gpu: GpuEmbedRoute, *, owned: Sequence[Any] = ()) -> None:
        self._owned = list(owned)
        self._gpu = gpu
        self._gate = new_image_gate()
        self._checked: dict[tuple[Any, Target], EmbedSpecs] = {}

    async def aclose(self) -> None:
        """Close what the factory handed over (the job wrapper closes the client it built)."""
        for resource in self._owned:
            closer = getattr(resource, 'aclose', None) or resource.close
            await closer()

    async def _check_model(self, space: repo.SpaceRow) -> EmbedSpecs:
        """The specs to embed ``space`` with, after the model check (made once per version and
        target): a library's is compared with the build of the encoder it chose, a workspace's with PE's."""
        known = self._checked.get((space.model_version_id, space.target))
        if known is not None:
            return known
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            version = await repo.get_model_version_by_id(session, space.model_version_id)
            library = await photo_state.is_library(session, space.project_id)
            encoder = await chosen_encoder(session, space.project_id) if library else None
        require_encoder(
            project=str(space.project_id),
            space_key=space.space_key,
            target=space.target,
            space_build=(
                EncoderBuild(version.triton_image_model, image_input_size(version.input_spec))
                if version and version.triton_image_model
                else None
            ),
            served_build=served_build_for(space.target, encoder),
            remedy=bound_remedy(str(space.project_id), library=library),
        )
        assert version is not None  # require_encoder refused a space with no version
        specs = _specs_of(version, space.target)
        self._checked[space.model_version_id, space.target] = specs
        return specs

    async def encode(
        self, space: repo.SpaceRow, docs: Sequence[DocRef]
    ) -> dict[int, Sequence[float]]:
        specs = await self._check_model(space)
        by_photo: dict[str, list[DocRef]] = defaultdict(list)
        for doc in docs:
            if doc.photo is not None:
                by_photo[doc.photo.key].append(doc)
        found: dict[int, Sequence[float]] = {}

        async def one(group: list[DocRef]) -> None:
            boxes: list[Sequence[float]] = [d.bbox_norm for d in group if d.bbox_norm is not None]
            frame = space.target is Target.FRAME
            if not frame and len(boxes) != len(group):
                return
            photo = group[0].photo
            if photo is None:
                return
            async with self._gate:
                vectors = await _target_vectors(
                    self._gpu,
                    photo,
                    boxes if space.target is Target.ITEM else [],
                    boxes if space.target is Target.BOX else [],
                    frame=frame,
                    specs=specs,
                )
            if vectors is None:
                return
            if frame:
                if vectors.frame is not None:
                    found[group[0].key] = float_list(vectors.frame)
                return
            rows = vectors.crops if space.target is Target.ITEM else vectors.regions
            for doc, row in zip(group, rows, strict=True):
                found[doc.key] = float_list(row)

        await run_all([one(group) for group in by_photo.values()])
        return found


__all__ = ['ReindexEncoder']
