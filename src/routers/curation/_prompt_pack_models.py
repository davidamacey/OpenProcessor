"""Wire models for ``/prompt_packs*``."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from src.schemas.curation.config_common import ActiveConfigResponse, ActiveRef, ValidationReport
from src.services.labeling.detector_hint import MAX_DETECTOR_HINT_PCT
from src.services.labeling.vlm_prompts import REPLY_KEY_CONTRACT


PackSourceWire = Literal['builtin', 'file', 'template', 'stored']


class AttributeSpecBody(BaseModel):
    """One pack-declared attribute (the schema of ``PromptPackBody.attributes``
    entries). ``values`` is an optional closed vocabulary (lowercase)."""

    key: str = Field(pattern=r'^[a-z][a-z0-9_]{0,31}$')
    description: str = Field(default='', max_length=300)
    values: list[str] = Field(default_factory=list, max_length=50)
    applies_to: Literal['item', 'box'] = 'item'


class PromptPackBody(BaseModel):
    """Every :class:`~src.services.labeling.vlm_prompts.PromptPack` field
    except ``name``. Defaults to ``''``/``{}`` so a partial draft can be
    posted to ``/validate`` -- ``pack_validation.validate_pack`` reports
    missing content as issues, not a pydantic 422."""

    class_system: str = ''
    class_user_template: str = ''
    open_class_system: str = ''
    open_class_user_template: str = ''
    combined_system: str = ''
    combined_user_template: str = ''
    combined_batch_system: str = ''
    combined_batch_rules: str = ''
    region_system: str = ''
    region_user: str = ''
    region_batch_system: str = ''
    region_batch_user: str = ''
    region_visible_system: str = ''
    region_visible_user: str = ''
    class_descriptions: dict[str, str] = Field(default_factory=dict)
    synonyms: dict[str, str] = Field(default_factory=dict)
    assist_system: str = ''
    assist_user_template: str = ''
    attributes_system: str = ''
    attributes_user_template: str = ''
    # Typed ``Any`` for the same reason as ``proposal_denylist``: a malformed entry
    # must come back as a validation issue. At most 16 entries.
    attributes: Annotated[
        Any,
        Field(
            default_factory=list,
            json_schema_extra={
                'type': 'array',
                'items': AttributeSpecBody.model_json_schema(),
                'maxItems': 16,
            },
        ),
    ]
    # Typed ``Any`` on purpose: a non-list or non-string entry must reach
    # ``validate_pack`` and come back as a validation issue, not a pydantic
    # 422. The schema still advertises ``list[str]`` to clients.
    proposal_denylist: Annotated[
        Any,
        Field(
            default_factory=list,
            json_schema_extra={'type': 'array', 'items': {'type': 'string'}},
        ),
    ]
    # Typed ``Any`` for the same reason: a bool/str/out-of-range value must come
    # back as a validation issue. 0 = off.
    detector_hint_min_confidence_pct: Annotated[
        Any,
        Field(
            default=0,
            json_schema_extra={
                'type': 'integer',
                'minimum': 0,
                'maximum': MAX_DETECTOR_HINT_PCT,
            },
        ),
    ]


class PromptPackSummary(BaseModel):
    name: str
    display_name: str = Field(description='The name to show; `name` is the id.')
    source: PackSourceWire
    read_only: bool
    revision: int | None
    etag: str
    description: str
    asks_region_text: bool
    active: bool
    active_revision: int | None = None
    updated_at: str | None = None


class PromptPackTemplateSummary(BaseModel):
    name: str
    source: Literal['template'] = 'template'
    read_only: Literal[True] = True
    path: str
    display_name: str | None = None


class PromptPackList(BaseModel):
    packs: list[PromptPackSummary]
    templates: list[PromptPackTemplateSummary]
    active: ActiveRef
    config_revision: int
    stale: bool = False


class PromptPackDoc(BaseModel):
    name: str
    display_name: str = Field(description='The name to show; `name` is the id.')
    source: PackSourceWire
    read_only: bool
    revision: int | None
    etag: str
    description: str
    body: PromptPackBody
    created_at: str | None = None
    updated_at: str | None = None
    updated_by: str | None = None
    cloned_from: str | None = None
    active: bool = False
    active_revision: int | None = None
    validation: ValidationReport | None = None


class PromptPackCreateRequest(BaseModel):
    name: str
    description: str = ''
    body: PromptPackBody


class PromptPackCloneRequest(BaseModel):
    new_name: str
    revision: int | None = None
    source: PackSourceWire | None = None
    description: str | None = None
    # the one legitimate cross-project read in this wave -- clone a
    # pack out of another project's config store. Read-only bind on
    # ``from_project``; the write always lands in the bound (target)
    # project.
    from_project: str | None = None


class PromptPackSaveRequest(BaseModel):
    expected_revision: int
    description: str | None = None
    body: PromptPackBody


class PromptPackValidateRequest(BaseModel):
    name: str | None = None
    body: PromptPackBody


class PromptPackRevisionSummary(BaseModel):
    revision: int
    saved_at: str | None
    cloned_from: str | None
    description: str


class PromptPackRevisionsResponse(BaseModel):
    name: str
    revisions: list[PromptPackRevisionSummary]


class PromptPackActivateRequest(BaseModel):
    revision: int | None = None
    expected_active: ActiveRef | None = None
    force: bool = False


class PromptPackRollbackRequest(BaseModel):
    expected_active: ActiveRef | None = None


class PromptPackFieldSchema(BaseModel):
    field: str
    label: str
    group: str
    kind: Literal['text', 'map', 'list', 'int', 'attributes']
    formatted: bool
    required_placeholders: list[str]
    allowed_placeholders: list[str]
    expected_reply_keys: list[str]
    optional_reply_keys: list[str]
    used_by: list[str]
    help: str


class PromptPackPlaceholderHelp(BaseModel):
    name: str
    meaning: str
    example: str


class PromptPackCallSchema(BaseModel):
    id: str
    label: str
    fields: list[str]
    testable: bool = True


class PromptPackSchema(BaseModel):
    fields: list[PromptPackFieldSchema]
    placeholders: list[PromptPackPlaceholderHelp]
    calls: list[PromptPackCallSchema]
    reply_key_contract: dict[str, dict[str, list[str]]] = Field(
        default_factory=lambda: {
            call_id: {'required': c['required'], 'optional': c['optional']}
            for call_id, c in REPLY_KEY_CONTRACT.items()
        }
    )


__all__ = [
    'ActiveConfigResponse',
    'AttributeSpecBody',
    'PackSourceWire',
    'PromptPackActivateRequest',
    'PromptPackBody',
    'PromptPackCallSchema',
    'PromptPackCloneRequest',
    'PromptPackCreateRequest',
    'PromptPackDoc',
    'PromptPackFieldSchema',
    'PromptPackList',
    'PromptPackPlaceholderHelp',
    'PromptPackRevisionSummary',
    'PromptPackRevisionsResponse',
    'PromptPackRollbackRequest',
    'PromptPackSaveRequest',
    'PromptPackSchema',
    'PromptPackSummary',
    'PromptPackTemplateSummary',
    'PromptPackValidateRequest',
]
