"""The encoder side of the re-index job: one decode per photo through the reprocess decode path.

``encode`` groups the documents by their photo (the record gave each its stored key and content) and
calls the reprocess embed path (``reprocess_embed._target_vectors``: the frame engine decodes the
photo by its stored key and embeds its boxes), so there is no second engine client and no second decode. Only the models the shared ``PEEncoder`` serves can be
built here (the frame encoder for a frame space, the crop encoder for an item or box space); a space of any other model is refused (fail closed) until its encoder is registered.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from src.config.projects import CORE_SLUG
from src.db.repos import embedding_spaces as repo, projects as projects_repo
from src.db.session import async_session_factory, project_tx
from src.domain.embedding_spaces import EncoderBuild, Target, image_input_size, require_encoder
from src.services.curation.reprocess_embed import _target_vectors, new_image_gate
from src.services.embedding_spaces.encoder_guard import served_build_for
from src.services.embedding_spaces.reindex import DocRef, Encoder
from src.utils.task_group import run_all
from src.utils.vectors import float_list


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.reprocess_gpu_embed import GpuEmbedRoute


class ReindexEncoder(Encoder):
    """``gpu`` is the frame-engine route; each document carries the photo the engine reads."""

    def __init__(self, gpu: GpuEmbedRoute, *, owned: Sequence[Any] = ()) -> None:
        self._owned = list(owned)
        self._gpu = gpu
        self._gate = new_image_gate()
        self._checked: set[tuple[Any, Target]] = set()

    async def aclose(self) -> None:
        """Close what the factory handed over (the job wrapper closes the client it built)."""
        for resource in self._owned:
            closer = getattr(resource, 'aclose', None) or resource.close
            await closer()

    async def _check_model(self, space: repo.SpaceRow) -> None:
        if (space.model_version_id, space.target) in self._checked:
            return
        async with async_session_factory()() as session, project_tx(session, space.project_id):
            version = await repo.get_model_version_by_id(session, space.model_version_id)
            owner = await projects_repo.get_by_id(session, space.project_id)
        require_encoder(
            project=str(space.project_id),
            space_key=space.space_key,
            target=space.target,
            space_build=(
                EncoderBuild(version.triton_image_model, image_input_size(version.input_spec))
                if version and version.triton_image_model
                else None
            ),
            served_build=served_build_for(
                space.target, core=owner is not None and owner.slug == CORE_SLUG
            ),
        )
        self._checked.add((space.model_version_id, space.target))

    async def encode(
        self, space: repo.SpaceRow, docs: Sequence[DocRef]
    ) -> dict[int, Sequence[float]]:
        await self._check_model(space)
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
