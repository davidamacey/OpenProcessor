"""Wire models for ``GET /curation/methods``.

Documentation/OpenAPI models only — the handler still returns
``strategy_registry.get_registry``'s plain dict verbatim. This module exists
so the generated TS contract declares the fields every consumer already
reads off a real response (``field_coverage`` / ``field_coverage_total`` in
particular), instead of typing the whole payload as a free-form object.

``StrategyEntry`` uses ``extra='allow'``: different axes attach different
extras (``purity``, ``requires_banner``, ``version``, ``writes``, …) that
this model does not enumerate — see ``strategy_registry.py`` for the axis
builders that produce them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrategyEntry(BaseModel):
    """One strategy/registry row across any axis (cluster / score / sort /
    overlay / export / detection_profile / prompt_pack)."""

    model_config = ConfigDict(extra='allow')

    id: str
    axis: str
    label: str
    status: Literal['stable', 'experimental', 'shadow', 'disabled']
    default: bool
    settable: bool | None = None
    requires_field: str | None = None
    field_coverage: int | None = Field(
        None,
        description=(
            '0 when no item of the project carries `requires_field`; null when some item does or '
            'the record does not count the field (a client hides an entry only on 0).'
        ),
    )
    field_coverage_total: int | None = Field(
        None,
        description="The project's exact item total; null for an entry with no `requires_field`.",
    )
    # set on ``vlm`` entries only (null everywhere else). ``status`` stays
    # inside its Literal; the endpoint's own health is served here.
    endpoint_status: Literal['ready', 'unprobed', 'probe_failed', 'unreachable'] | None = None
    endpoint_status_label: str | None = None
    sends_images_externally: bool | None = None
    warning: str | None = None
    # ``diverse`` overlay only: largest accepted ``k`` for ``GET /crops?order=diverse``
    # (``max_k``) and ``POST /select/diverse`` (``select_max_k``).
    max_k: int | None = None
    select_max_k: int | None = None
    default_ack_recorded: bool | None = None
    per_run_ack_required: bool | None = None


class MethodAxis(BaseModel):
    """One axis's served copy:
    Cropwright's dropdown/blurb text for an axis, instead of a
    client-side hardcoded string per axis id."""

    axis: str
    label: str
    description: str


class MethodsResponse(BaseModel):
    """``GET /curation/methods`` response: every strategy across every axis
    plus the feature flags that gated each entry's status."""

    strategies: list[StrategyEntry]
    flags: dict[str, bool]
    axes: list[MethodAxis] = []


__all__ = ['MethodsResponse', 'StrategyEntry']
