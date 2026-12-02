"""The check every vector writer makes: the bound project's space is the encoder's space.

``item`` and ``box`` vectors are made by the crop encoder, ``frame`` vectors by the frame encoder
(:func:`served_build_for`: the model and its input size). A workspace is served by PE
(:func:`~src.clients.pe_encoder.served_encoder_for`); a library by the deployment's library
encoder (``OP_CORE_ENCODER``, :func:`~src.services.core_encoder.core_encoder`). A writer calls
:func:`require_encoder_for` with the targets it writes before it encodes, so a project of another
encoder (one created before the crop encoder, at the other crop input size, or a library of the
other library encoder) is refused rather than given vectors of a space it does not have. The
comparison is :func:`~src.domain.embedding_spaces.encoder_mismatch_message`, the same one the
re-index job and search by picture make; :func:`encoder_mismatch_of` serves the same finding for a
project record.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.clients.pe_encoder import served_encoder_for
from src.config.project_context import current_project
from src.domain.embedding_spaces import (
    EmbeddingSpaceError,
    EncoderBuild,
    Target,
    encoder_mismatch_message,
    require_encoder,
)
from src.services.core_encoder import core_encoder
from src.services.curation.ingest_library import is_library
from src.services.embedding_spaces.resolve import embedding_space, primary_spaces
from src.services.projects.store import find_row


if TYPE_CHECKING:
    from src.domain.embedding_spaces import ResolvedSpace


def served_build_for(target: Target, *, library: bool) -> EncoderBuild:
    """The image encoder build whose vectors fill a space of ``target`` in a project of that kind.

    A library's frame, video-frame, item and box vectors come from the deployment's library encoder; a
    workspace's from PE; the face space is ArcFace for both.
    """
    if not library or target is Target.FACE:
        return served_encoder_for(target)
    frame_use = target in (Target.FRAME, Target.VIDEO_FRAME)
    use = core_encoder().frame if frame_use else core_encoder().crop
    return EncoderBuild(use.model, use.size)


def bound_remedy(slug: str, *, library: bool) -> str | None:
    """The sentence a refusal gives a library whose vectors are of the other library encoder;
    ``None`` (the workspace sentence, re-ingest) for a workspace."""
    if not library:
        return None
    return f're-embed it: POST /curation/projects/{slug}/library/encoder/re_embed'


async def require_encoder_for(*targets: Target) -> None:
    """Raise ``EmbeddingSpaceError`` unless each target's primary space of the bound project is
    registered for the model that encodes it."""
    project = current_project().record.slug
    library = is_library()
    for target in targets:
        space = await embedding_space(target)
        require_encoder(
            project=project,
            space_key=space.space_key,
            target=target,
            space_build=space.encoder_build,
            served_build=served_build_for(target, library=library),
            remedy=bound_remedy(project, library=library),
        )


@dataclass(frozen=True)
class SpaceMismatch:
    target: str
    space_key: str
    registered_model: str | None
    encoder_model: str
    message: str


@dataclass(frozen=True)
class EncoderMismatch:
    """What a project's record serves: its item or box spaces are of another model than the
    deployment's encoders, so its writers refuse (``message`` is theirs, joined)."""

    message: str
    spaces: tuple[SpaceMismatch, ...]


async def _is_library_slug(slug: str) -> bool:
    row = await find_row(slug)
    return row is not None and row.kind == 'library'


def _mismatches(
    slug: str, spaces: tuple[ResolvedSpace, ...], *, library: bool
) -> list[SpaceMismatch]:
    found: list[SpaceMismatch] = []
    for space in spaces:
        if space.target not in (Target.ITEM, Target.BOX):
            continue
        served = served_build_for(space.target, library=library)
        message = encoder_mismatch_message(
            project=slug,
            space_key=space.space_key,
            target=space.target,
            space_build=space.encoder_build,
            served_build=served,
            remedy=bound_remedy(slug, library=library),
        )
        if message is not None:
            found.append(
                SpaceMismatch(
                    space.target.value,
                    space.space_key,
                    space.triton_image_model,
                    served.model,
                    message,
                )
            )
    return found


async def encoder_mismatch_of(slug: str) -> EncoderMismatch | None:
    """The item and box spaces of project ``slug`` that are not the encoders' space, or ``None``
    when they all are (nothing is stored: read from the registry at call time). A project with no
    registered spaces (being created, deleted) has nothing to compare.

    Under ``pe`` a library and a workspace are served by the same builds, so the project's kind is
    read only when the library encoder is not PE, or to word the remedy of a finding."""
    try:
        spaces = await primary_spaces(slug)
    except EmbeddingSpaceError:
        return None
    under_pe = core_encoder().key == 'pe'
    found = _mismatches(slug, spaces, library=False if under_pe else await _is_library_slug(slug))
    if found and under_pe and await _is_library_slug(slug):
        found = _mismatches(slug, spaces, library=True)
    if not found:
        return None
    return EncoderMismatch(' '.join(s.message for s in found), tuple(found))


__all__ = [
    'EncoderMismatch',
    'SpaceMismatch',
    'bound_remedy',
    'encoder_mismatch_of',
    'require_encoder_for',
    'served_build_for',
]
