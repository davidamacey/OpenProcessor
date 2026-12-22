"""Wire model of ``GET {api_prefix}/system/capabilities``: what this deployment can do and, for each
feature that is off, why, in one sentence the screen shows."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import LibraryResponse, collect_wire_models, example


CapabilityReason = Literal[
    'tier_off',
    'footprint_off',
    'gpu_too_small',
    'model_not_built',
    'model_turned_off',
    'endpoint_not_configured',
]
CapabilityFeatureName = Literal[
    'video_analysis',
    'local_vlm',
    'photo_lookup',
    'training',
    'slideshow_render',
    'workspaces',
    'faces',
    'copy_text',
    'plate_text',
    'semantic_search',
    'phone_upload',
    'model_upload',
]


class CapabilityGpu(LibraryResponse):
    """The card the frame engine serves from, as the GPU worker recorded it."""

    model_config = example(
        name='NVIDIA GeForce RTX 3050 Ti Laptop GPU',
        memory_mib=4096,
        compute_capability='8.6',
        budget_mib=3277,
    )

    name: str = Field(description='The card name.')
    memory_mib: int = Field(description='Total memory of the card, in MiB.')
    compute_capability: str = Field(description='CUDA compute capability, for example `8.6`.')
    budget_mib: int = Field(
        description='The free memory this footprint plans its models within, in MiB.'
    )


class CapabilityFeature(LibraryResponse):
    """One feature of the deployment: on or off, and why it is off."""

    model_config = example(
        name='video_analysis',
        label='Video analysis',
        available=False,
        reason='footprint_off',
        words='Video analysis is off on the tiny footprint to keep the card free for photos.',
    )

    name: CapabilityFeatureName = Field(description='Stable name of the feature.')
    label: str = Field(description='The name to show.')
    available: bool = Field(description='Whether the feature works in this deployment.')
    reason: CapabilityReason | None = Field(description='Why it is off; null when it is available.')
    words: str = Field(
        description='One sentence for the screen (US English): what is on, or why it is off and '
        'what turns it on.'
    )


class SystemCapabilities(LibraryResponse):
    """The deployment's footprint, tiers and card, and one row per feature."""

    model_config = example(
        footprint='small',
        tiers=['core', 'curation', 'cropwright'],
        gpu=None,
        features=[],
    )

    footprint: str = Field(description='`tiny`, `small` or `standard` (`OP_FOOTPRINT`).')
    tiers: list[str] | None = Field(
        description='The tiers the installer set up, in installer order; null when the install '
        'is not managed (every tier counts as installed).'
    )
    gpu: CapabilityGpu | None = Field(
        description='The card the frame engine serves from; null when no GPU worker has recorded one.'
    )
    features: list[CapabilityFeature] = Field(description='One row per feature, in a fixed order.')


WIRE_MODELS = collect_wire_models(__name__, globals())

__all__ = [
    'WIRE_MODELS',
    'CapabilityFeature',
    'CapabilityFeatureName',
    'CapabilityGpu',
    'CapabilityReason',
    'SystemCapabilities',
]
