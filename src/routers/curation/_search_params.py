"""What the three semantic search routes share: the filter query parameters, the
enabled check and the keyword arguments every search service takes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, HTTPException, Query, Request

from src.config.env import env_bool
from src.config.project_context import current_project
from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services.core_encoder import core_encoder
from src.services.embedding_spaces.text_towers import text_tower_for


if TYPE_CHECKING:
    from src.domain.embedding_spaces import ResolvedSpace


def semantic_search_enabled() -> bool:
    """Read fresh each call (not a module constant) -- the live-read convention
    ``strategy_registry.py`` documents, so tests can ``monkeypatch.setenv`` without
    reimporting."""
    return env_bool('OP_SEMANTIC_SEARCH_ENABLED', default=True)


@dataclass
class SearchWindow:
    """The page, filters and space selection of a semantic search request."""

    page: Annotated[int, Query(ge=1)] = 1
    page_size: Annotated[int, Query(ge=1, le=200)] = 30
    date_from: Annotated[
        str | None, Query(description='ISO date/datetime lower bound on created_at.')
    ] = None
    date_to: Annotated[
        str | None, Query(description='ISO date/datetime upper bound on created_at.')
    ] = None
    min_blur_ratio: Annotated[float | None, Query(ge=0.0)] = None
    hide_near_duplicates: bool = False
    min_score: Annotated[
        float | None,
        Query(ge=0.0, le=1.0, description='Drop hits below this cosine-similarity score.'),
    ] = None
    include_test: bool = False
    space: Annotated[
        str | None,
        Query(
            description=(
                "The space to search (a live space key of the target); default the target's "
                'primary. Echoed in the response as `space`.'
            )
        ),
    ] = None
    fuse: Annotated[
        list[str] | None,
        Query(
            description=(
                'More live space keys to search; the per-space rankings are merged by reciprocal '
                'rank fusion. Each item keeps the cosine `semantic_score` of the first space that '
                'found it and names it in `score_space`.'
            )
        ),
    ] = None

    def service_kwargs(self) -> dict[str, Any]:
        """The keyword arguments every ``semantic_*_search`` service takes from this window."""
        return {
            'page': self.page,
            'page_size': self.page_size,
            'date_from': self.date_from,
            'date_to': self.date_to,
            'min_blur_ratio': self.min_blur_ratio,
            'hide_near_duplicates': self.hide_near_duplicates,
            'min_score': self.min_score,
            'include_test': self.include_test,
            'space_key': self.space,
            'fuse': self.fuse or [],
        }


SearchWindowQuery = Annotated[SearchWindow, Depends()]


def require_search_enabled() -> None:
    """Refuse (400) when semantic search is switched off."""
    if not semantic_search_enabled():
        raise HTTPException(
            status_code=400,
            detail='semantic search is disabled (OP_SEMANTIC_SEARCH_ENABLED is set off; unset it or set 1 to enable)',
        )


def ready_text_encoder(request: Request, what: str) -> Any:
    """The PE text encoder the lifespan put on ``app.state``, or 503 when it is absent or cold
    (``what`` names the caller in the message)."""
    encoder = getattr(request.app.state, 'pe_encoder', None)
    if encoder is None or not encoder.ensure_text_ready():
        model = TritonModelConfig.PE_TEXT_MODEL if encoder is None else encoder.text_model
        raise HTTPException(
            status_code=503,
            detail=(
                f"{what} needs Triton's text model '{model}' and it is not ready: "
                'install it with ./openprocessor models install and check GET /health/pe_text'
            ),
        )
    return encoder


def ready_text_tower(request: Request, what: str, space: ResolvedSpace) -> Any:
    """The ready text tower of the text model behind ``space`` (PE-Core's from ``app.state``,
    MobileCLIP's from the process), or 503 naming that model when it is absent or cold. When the
    space is not the deployment's library encoder the 503 also names the re-embed route: a library
    that needs the switch is given a way out, not only a missing model."""
    pe = getattr(request.app.state, 'pe_encoder', None)
    model = space.triton_text_model
    if pe is None and model == TritonModelConfig.PE_TEXT_MODEL:
        tower = None
    else:
        try:
            tower = text_tower_for(space, pe)
        except EmbeddingSpaceError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    if tower is not None and tower.ensure_text_ready():
        return tower
    detail = f"{what} needs Triton's text model '{model}' and it is not ready: " + (
        'install it with ./openprocessor models install and check GET /health/pe_text'
        if model == TritonModelConfig.PE_TEXT_MODEL
        else 'install it with ./openprocessor models install'
    )
    if space.space_key != core_encoder().frame.space:
        slug = current_project().record.slug
        detail += (
            f'. This library does not use the encoder of this install: re-embed it with '
            f'POST /curation/projects/{slug}/library/encoder/re_embed'
        )
    raise HTTPException(status_code=503, detail=detail)


def search_executor() -> Any:
    """The shared executor the text encoding runs on; ``None`` (the event loop's default one) when
    the lifespan has not run, as in a router-only TestClient. Looked up at call time so a test
    replaces the accessor in one place (``src.app.resources``)."""
    from src.app.resources import get_shared_executor

    try:
        return get_shared_executor()
    except RuntimeError:
        return None
