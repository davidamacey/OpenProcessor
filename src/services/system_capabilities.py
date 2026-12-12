"""The capability document: for each feature, whether this deployment can do it and, when it cannot,
the one reason and the sentence the screen shows (deployment profiles plan, section 8).

``features`` is a pure function of :class:`Facts`, so every rule is a unit test with no database.
``system_capabilities`` gathers the facts: the footprint and the installed tiers (config), the
serving inventory (``serving_reports``, which holds what each Triton server reports) and the card
(``gpu_devices``).

A model counts as built when a server reports it ``ready``, ``loading`` or ``unloading``, or, when
Triton loads models on demand (``OP_MODEL_ON_DEMAND``), when it reports ``unavailable``: an idle
unload leaves exactly that state, and the readiness rule of plan section 6.6 reads it the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config import get_settings
from src.config.env import env_bool, env_optional_str
from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER, faces_enabled
from src.config.footprint import HOME_FOOTPRINTS, footprint, value
from src.config.identity_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL
from src.config.installed_tiers import TIER_ORDER, installed_tiers
from src.config.video_engine import VideoEngineSettings
from src.db.repos import gpu_devices, serving_reports
from src.db.session import async_session_factory, deployment_tx
from src.schemas.curation.system_capabilities import (
    CapabilityFeature,
    CapabilityFeatureName,
    CapabilityGpu,
    CapabilityReason,
    SystemCapabilities,
)
from src.services.core_encoder import install_encoder


if TYPE_CHECKING:
    from collections.abc import Callable


# Every catalog row of the local VLM needs 15 GB or more (plan section 6.5).
LOCAL_VLM_MIN_MEMORY_MIB: Final = 15 * 1024
_BUILT_STATES: Final = frozenset({'ready', 'loading', 'unloading'})
_ON_DEMAND_BUILT_STATE: Final = 'unavailable'
_ENABLE_EXPORT_COMMAND: Final = 'docker compose --profile export up -d model-export-worker'


@dataclass(frozen=True)
class Facts:
    """What the rules read."""

    footprint: str
    tiers: tuple[str, ...] | None
    gpu: CapabilityGpu | None
    built_models: frozenset[str]
    endpoint_configured: bool
    faces_enabled: bool
    semantic_search_enabled: bool
    video_analyse: bool


LABELS: Final[dict[CapabilityFeatureName, str]] = {
    'video_analysis': 'Video analysis',
    'local_vlm': 'Local labeling model',
    'photo_lookup': 'What is this?',
    'training': 'Training',
    'slideshow_render': 'Slideshow videos',
    'workspaces': 'Workspaces',
    'faces': 'Faces',
    'copy_text': 'Copy text from photos',
    'identity_text': 'Plate text',
    'semantic_search': 'Search by meaning',
    'phone_upload': 'Phone backup',
    'model_upload': 'Model upload',
}


def _on(name: CapabilityFeatureName, words: str) -> CapabilityFeature:
    return CapabilityFeature(
        name=name, label=LABELS[name], available=True, reason=None, words=words
    )


def _off(name: CapabilityFeatureName, reason: CapabilityReason, words: str) -> CapabilityFeature:
    return CapabilityFeature(
        name=name, label=LABELS[name], available=False, reason=reason, words=words
    )


def _tier_command(missing: str, facts: Facts) -> str:
    wanted = {*(facts.tiers or ()), missing}
    ordered = sorted(wanted, key=lambda t: TIER_ORDER.index(t) if t in TIER_ORDER else 99)
    return f'run the installer again with --tiers {",".join(ordered)}'


def _tier_missing(facts: Facts, tier: str) -> bool:
    return facts.tiers is not None and tier not in facts.tiers


def _models_missing(facts: Facts, models: list[str]) -> list[str]:
    return [m for m in models if m not in facts.built_models]


def _needs_models(
    facts: Facts, name: CapabilityFeatureName, models: list[str], label: str, on_words: str
) -> CapabilityFeature:
    missing = _models_missing(facts, models)
    if missing:
        return _off(
            name,
            'model_not_built',
            f'{label} needs {", ".join(missing)}, which this server does not have built. '
            'Build the models with ./openprocessor models install.',
        )
    return _on(name, on_words)


def _video_analysis(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'video_analysis'
    if facts.footprint == 'tiny':
        return _off(
            name,
            'footprint_off',
            'Video analysis is off on the tiny footprint, which keeps the card free for photos. '
            'Videos are still saved and played.',
        )
    if not facts.video_analyse:
        return _off(
            name,
            'footprint_off',
            'Video analysis is switched off for this deployment (OP_VIDEO_ANALYSE=off). '
            'Videos are still saved and played.',
        )
    return _on(name, 'Videos are analyzed for objects and people.')


def _local_vlm(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'local_vlm'
    if _tier_missing(facts, 'vlm'):
        return _off(
            name,
            'tier_off',
            f'The local labeling model is not installed: {_tier_command("vlm", facts)}.',
        )
    gpu = facts.gpu
    if gpu is not None and gpu.memory_mib < LOCAL_VLM_MIN_MEMORY_MIB:
        return _off(
            name,
            'gpu_too_small',
            f'The local labeling model needs a card with at least {LOCAL_VLM_MIN_MEMORY_MIB // 1024} GB; '
            f'this one has {gpu.memory_mib // 1024} GB. A remote endpoint can stand in for it.',
        )
    return _on(name, 'A labeling model can run on this machine.')


def _photo_lookup(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'photo_lookup'
    if not facts.endpoint_configured:
        return _off(
            name,
            'endpoint_not_configured',
            'What is this? needs a labeling model. Add an endpoint in Settings, Labeling models.',
        )
    return _on(name, 'A photo can be looked up with the labeling model.')


def _training(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'training'
    if _tier_missing(facts, 'trainer'):
        return _off(
            name,
            'tier_off',
            f'Training is not installed: {_tier_command("trainer", facts)}.',
        )
    if facts.footprint == 'tiny':
        return _off(
            name,
            'footprint_off',
            'Training is off on the tiny footprint, which keeps the card free for photos.',
        )
    return _on(name, 'Models can be trained on a workspace.')


def _slideshow_render(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'slideshow_render'
    if _tier_missing(facts, 'render'):
        return _off(
            name,
            'tier_off',
            f'Slideshow videos are not installed: {_tier_command("render", facts)}.',
        )
    if facts.footprint == 'tiny':
        return _off(
            name,
            'footprint_off',
            'Slideshow videos are off on the tiny footprint, which keeps the card free for photos.',
        )
    return _on(name, 'Memories can be rendered as slideshow videos.')


def _workspaces(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'workspaces'
    if facts.tiers is not None and 'curation' not in facts.tiers:
        return _off(
            name,
            'tier_off',
            'This install has the photo library only. Workspaces for labeling and training need '
            f'the curation tier: {_tier_command("curation", facts)}.',
        )
    return _on(name, 'Workspaces for labeling and training are available.')


def _faces(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'faces'
    if not facts.faces_enabled:
        return _off(
            name,
            'footprint_off',
            'Faces are switched off for this deployment (OP_FACES_ENABLED=false).',
        )
    return _needs_models(
        facts,
        name,
        [FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER],
        'Face recognition',
        'Faces are found and grouped by person.',
    )


def _copy_text(facts: Facts) -> CapabilityFeature:
    models = get_settings().models
    return _needs_models(
        facts,
        'copy_text',
        [models.OCR_DET_MODEL, models.OCR_REC_MODEL],
        'Copying text from a photo',
        'Text in a photo can be selected and copied.',
    )


@dataclass(frozen=True)
class IdentityTextStatus:
    """Whether plates can be read here, why not, and which readers read them."""

    available: bool
    reason: CapabilityReason | None
    words: str
    reader: Literal['pair', 'ocr_only']


def identity_text_status_of(built: frozenset[str]) -> IdentityTextStatus:
    """The plate detector and PP-OCR are needed; the plate reader is not (PP-OCR reads alone, and the
    screen says so)."""
    models = get_settings().models
    reader: Literal['pair', 'ocr_only'] = 'pair' if PLATE_READER_MODEL in built else 'ocr_only'
    if PLATE_DETECTOR_MODEL not in built:
        return IdentityTextStatus(
            False,
            'model_not_built',
            f'Plate reading needs the plate detector ({PLATE_DETECTOR_MODEL}), which is not published and '
            'which this server does not have. Put a one-class detector (a .pt or an ONNX export) at '
            f'pytorch_models/{PLATE_DETECTOR_MODEL}/{PLATE_DETECTOR_MODEL}.pt in the model cache, then run: '
            f'./openprocessor models install --only {PLATE_DETECTOR_MODEL}',
            reader,
        )
    missing = [m for m in (models.OCR_DET_MODEL, models.OCR_REC_MODEL) if m not in built]
    if missing:
        return IdentityTextStatus(
            False,
            'model_not_built',
            f'Plate reading needs {", ".join(missing)}, which this server does not have built. '
            'Install it with: ./openprocessor models install --only ocr',
            reader,
        )
    words = (
        'Plates are found and read by two readers that check each other.'
        if reader == 'pair'
        else 'Plates are found and read by PP-OCR alone: the plate reader is not installed '
        '(./openprocessor models install --only plate_reader).'
    )
    return IdentityTextStatus(True, None, words, reader)


def _identity_text(facts: Facts) -> CapabilityFeature:
    status = identity_text_status_of(facts.built_models)
    if status.available:
        return _on('identity_text', status.words)
    assert status.reason is not None
    return _off('identity_text', status.reason, status.words)


def _semantic_search(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'semantic_search'
    if not facts.semantic_search_enabled:
        return _off(
            name,
            'footprint_off',
            'Search by meaning is switched off for this deployment (OP_SEMANTIC_SEARCH_ENABLED=false).',
        )
    core = install_encoder()
    return _needs_models(
        facts,
        name,
        [core.frame.model, core.text_model],
        'Search by meaning',
        'Photos can be found by describing them.',
    )


def _phone_upload(_facts: Facts) -> CapabilityFeature:
    return _on('phone_upload', 'The phone app can back up photos to this server.')


def _model_upload(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'model_upload'
    if facts.footprint in HOME_FOOTPRINTS:
        return _off(name, 'footprint_off', export_off_words(facts.footprint))
    return _on(name, 'A detector can be uploaded and built into an engine.')


def export_off_words(footprint_name: str) -> str:
    """The sentence of the refusal of a model upload or export when a home footprint has no
    export worker running; it names the command that starts one."""
    return (
        f'Uploading and building models is off on the {footprint_name} footprint, which runs no '
        f'export worker. Start one with: {_ENABLE_EXPORT_COMMAND}'
    )


_RULES: Final[tuple[Callable[[Facts], CapabilityFeature], ...]] = (
    _video_analysis,
    _local_vlm,
    _photo_lookup,
    _training,
    _slideshow_render,
    _workspaces,
    _faces,
    _copy_text,
    _identity_text,
    _semantic_search,
    _phone_upload,
    _model_upload,
)


def features(facts: Facts) -> list[CapabilityFeature]:
    """One row per feature, in the fixed order of ``CapabilityFeatureName``."""
    return [rule(facts) for rule in _RULES]


def built_models(states: set[tuple[str, str]], *, on_demand: bool) -> frozenset[str]:
    """The models a server serves, or (on demand) can load again after an idle unload."""
    built = _BUILT_STATES | ({_ON_DEMAND_BUILT_STATE} if on_demand else set())
    return frozenset(model for model, state in states if state in built)


def _triton_position() -> int:
    raw = env_optional_str('FRAME_ENGINE_GPU_ID')
    first = (raw or '0').split(',')[0].strip()
    return int(first) if first.isdigit() else 0


def _on_demand(name: str) -> bool:
    return env_bool('OP_MODEL_ON_DEMAND', value(name, 'OP_MODEL_ON_DEMAND') == 'true')


async def identity_text_status() -> IdentityTextStatus:
    """The plate-reading status of this deployment: one read of the serving inventory."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'plate reading status: the serving inventory'),
    ):
        states = await session.run_sync(serving_reports.model_states)
    return identity_text_status_of(built_models(states, on_demand=_on_demand(footprint())))


async def _read_facts() -> Facts:
    name = footprint()
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'system capabilities: the serving inventory and the card'),
    ):
        states = await session.run_sync(serving_reports.model_states)
        cards = await session.run_sync(
            lambda sync: gpu_devices.at_positions(sync, [_triton_position()])
        )
    card = cards[0] if cards else None
    return Facts(
        footprint=name,
        tiers=installed_tiers(),
        gpu=None
        if card is None
        else CapabilityGpu(
            name=card.name,
            memory_mib=card.memory_total_mib,
            compute_capability=card.compute_capability,
            budget_mib=int(value(name, 'MIN_FREE_VRAM_MIB')),
        ),
        built_models=built_models(states, on_demand=_on_demand(name)),
        endpoint_configured=await _endpoint_configured(),
        faces_enabled=faces_enabled(),
        semantic_search_enabled=env_bool('OP_SEMANTIC_SEARCH_ENABLED', default=True),
        video_analyse=VideoEngineSettings.from_env().analyse == 'on',
    )


async def _endpoint_configured() -> bool:
    from src.services.config_store import get_global_config_store
    from src.services.labeling.vlm_endpoints import available_vlm_endpoints

    await get_global_config_store().ensure_fresh()
    return bool(available_vlm_endpoints())


async def system_capabilities() -> SystemCapabilities:
    """The document ``GET /curation/system/capabilities`` serves."""
    facts = await _read_facts()
    return SystemCapabilities(
        footprint=facts.footprint,
        tiers=None if facts.tiers is None else list(facts.tiers),
        gpu=facts.gpu,
        features=features(facts),
    )


__all__ = [
    'Facts',
    'IdentityTextStatus',
    'SystemCapabilities',
    'built_models',
    'export_off_words',
    'features',
    'identity_text_status',
    'identity_text_status_of',
    'system_capabilities',
]
