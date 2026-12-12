"""The check every vector writer makes: the bound project's space is the encoder's space.

``item`` and ``box`` vectors are made by the crop encoder, ``frame`` vectors by the frame encoder
(:func:`served_build_for`: the model and its input size). A workspace is served by PE
(:func:`~src.clients.pe_encoder.served_encoder_for`); a library by the encoder it chose
(:func:`~src.services.library.encoder_choice.library_encoder`, the install's ``OP_CORE_ENCODER``
until it chooses). A writer calls :func:`require_encoder_for` with the targets it writes before it
encodes, so a project of another encoder (one created before the crop encoder, at the other crop
input size, or a library whose vectors are not of its chosen encoder yet) is refused rather than
given vectors of a space it does not have. The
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
from src.services.core_encoder import install_encoder
from src.services.embedding_spaces.resolve import embedding_space, forget_spaces, primary_spaces
from src.services.library.encoder_choice import library_encoder, project_encoder
from src.services.projects.store import find_row


if TYPE_CHECKING:
    from src.domain.embedding_spaces import ResolvedSpace
    from src.services.core_encoder import CoreEncoder


def served_build_for(target: Target, encoder: CoreEncoder | None) -> EncoderBuild:
    """The image encoder build whose vectors fill a space of ``target``: ``encoder`` is the
    library's (:mod:`src.services.library.encoder_choice`), ``None`` for a workspace.

    A library's frame, video-frame, item, box and video-track vectors come from its encoder; a workspace's from
    PE; the face space is ArcFace for both.
    """
    if encoder is None or target is Target.FACE:
        return served_encoder_for(target)
    use = encoder.frame if target in (Target.FRAME, Target.VIDEO_FRAME) else encoder.crop
    return EncoderBuild(use.model, use.size)


def bound_remedy(slug: str, *, library: bool) -> str | None:
    """The sentence a refusal gives a library whose vectors are not of its chosen encoder;
    ``None`` (the workspace sentence, re-ingest) for a workspace."""
    if not library:
        return None
    return f're-embed it: POST /curation/projects/{slug}/library/encoder/re_embed'


SWITCHING_CODE = 'library_encoder_switching'
SWITCHING_RETRY_AFTER_S = 5
"""Seconds a held writer is told to wait: a re-embed of an empty or small library ends within one
or two polls of the epoch."""


async def _space_now(target: Target, served: EncoderBuild, slug: str) -> ResolvedSpace:
    """The bound project's primary space for ``target``; a cached space of another build is read
    again from the registry first, so a flip another process made is never refused as a mismatch."""
    space = await embedding_space(target)
    if space.encoder_build != served:
        forget_spaces(slug)
        space = await embedding_space(target)
    return space


async def require_encoder_for(*targets: Target) -> None:
    """Raise ``EmbeddingSpaceError`` unless each target's primary space of the bound project is
    registered for the model that encodes it.

    A workspace's mismatch is a refusal (409): its spaces are of another model for good. A
    library's is a hold (503 ``library_encoder_switching`` with ``Retry-After``): it chose an
    encoder its spaces are not of yet, the re-embed is on its way, and a caller that waits
    (a bulk run does) is served by the chosen encoder once the spaces flip.
    """
    project = current_project().record.slug
    encoder = await project_encoder()
    library = encoder is not None
    for target in targets:
        served = served_build_for(target, encoder)
        space = (
            await _space_now(target, served, project) if library else await embedding_space(target)
        )
        require_encoder(
            project=project,
            space_key=space.space_key,
            target=target,
            space_build=space.encoder_build,
            served_build=served,
            status=503 if library else 409,
            code=SWITCHING_CODE if library else 'embedding_model_unavailable',
            retry_after=SWITCHING_RETRY_AFTER_S if library else None,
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


async def _encoder_of_slug(slug: str) -> CoreEncoder | None:
    """The library encoder of project ``slug`` (its choice; the built-in library's is the
    install's), ``None`` for a workspace or a project that is not there."""
    row = await find_row(slug)
    if row is None or row.kind != 'library':
        return None
    if row.reserved:
        return install_encoder()
    return await library_encoder(row.id)


def _mismatches(
    slug: str, spaces: tuple[ResolvedSpace, ...], encoder: CoreEncoder | None
) -> list[SpaceMismatch]:
    found: list[SpaceMismatch] = []
    for space in spaces:
        if space.target not in (Target.ITEM, Target.BOX):
            continue
        served = served_build_for(space.target, encoder)
        message = encoder_mismatch_message(
            project=slug,
            space_key=space.space_key,
            target=space.target,
            space_build=space.encoder_build,
            served_build=served,
            remedy=bound_remedy(slug, library=encoder is not None),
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
    """The item and box spaces of project ``slug`` that are not its encoders' space, or ``None``
    when they all are (nothing is stored: read from the registry and the library's choice at call
    time). A project with no registered spaces (being created, deleted) has nothing to compare."""
    try:
        spaces = await primary_spaces(slug)
    except EmbeddingSpaceError:
        return None
    found = _mismatches(slug, spaces, await _encoder_of_slug(slug))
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
