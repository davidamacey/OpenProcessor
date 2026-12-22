"""Wire models of ``GET /models/catalog``: what every model of the deployment is, what it costs and whether it is on.

The answer carries every word and list the Models screen shows; the screen computes none of them.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.domain.model_catalog_words import GroupKey
from src.schemas.models import ExportStatus


CatalogKind = Literal['built_in', 'add_on', 'uploaded', 'promoted']
EngineState = Literal['READY', 'LOADING', 'UNLOADING', 'UNAVAILABLE']
VramSource = Literal['engine_record', 'measured', 'unknown']
CatalogUserKind = Literal['ingest_profile', 'region_profile', 'video_default']


class _Wire(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class CatalogStage(_Wire):
    stage: str = Field(description='The processing stage, as the processing choice names it.')
    label: str


class CatalogUser(_Wire):
    """One thing that names the model."""

    kind: CatalogUserKind
    project: str | None = Field(
        description='The slug of the project; `null` for the video default.'
    )
    profile: str | None
    words: str


class CatalogConversion(_Wire):
    """The newest export of an uploaded model."""

    state: ExportStatus
    step: str
    progress: float = Field(ge=0, le=100)
    code: str | None
    words: str


class CatalogModel(_Wire):
    name: str
    display_name: str
    kind: CatalogKind
    group: GroupKey
    purpose: str
    task: str | None = Field(
        description='`detect` means `POST /detect?model_name=` runs it; `null` when no task names it.'
    )
    stages: list[CatalogStage]
    model_set: str
    project: str | None = Field(description='The slug of the project that trained and promoted it.')
    in_start_list: bool = Field(description='The engine loads it when it starts.')
    on: bool
    can_turn_off: bool
    locked_reason: str | None
    built: bool = Field(description='Its weights are on this server, ready to load.')
    state: EngineState | None = Field(
        description='`null` while the engine does not answer or does not list the model.'
    )
    state_reason: str | None
    state_words: str
    disk_mib: int | None
    vram_mib: int | None = Field(description='Never 0 for a figure that is not known.')
    vram_source: VramSource
    vram_words: str
    last_used_at: dt.datetime | None
    class_names: list[str]
    conversion: CatalogConversion | None
    used_by: list[CatalogUser]
    used_by_more: int = Field(description='Users past the ones named in `used_by`.')


class CatalogGroup(_Wire):
    key: GroupKey
    title: str
    help: str


class CatalogService(_Wire):
    """Another service that holds memory on the engine's card."""

    name: str
    tier: str
    words: str


class CatalogCard(_Wire):
    name: str | None
    total_mib: int | None
    engine_mib: int | None = Field(description='Device memory the engine leases for its models.')
    reserve_mib: int
    free_for_models_mib: int | None = Field(
        description='The card without the reserve and what the engine holds; other services not counted.'
    )
    words: str
    services: list[CatalogService]


class ModelCatalogResponse(_Wire):
    models: list[CatalogModel]
    groups: list[CatalogGroup] = Field(description='In the order the screen shows them.')
    card: CatalogCard
    more_not_listed: bool
    engine_reachable: bool
    settings_revision: int = Field(
        description='The `expected_revision` of `PATCH /curation/admin/settings`.'
    )
    upload_words: str
    applies_words: str
