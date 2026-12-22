"""The capability document: for each feature, whether this deployment can do it and, when it cannot,
the one reason and the sentence the screen shows (deployment profiles plan, section 8).

``features`` is a pure function of :class:`Facts`, so every rule is a unit test with no database.
``system_capabilities`` gathers the facts: the footprint and the installed tiers (config), the
serving inventory (``serving_reports``, which holds what each Triton server reports) and the card
(``gpu_devices``).

A model counts as built when a server reports it ``ready``, ``loading``, ``unloading`` or
``unavailable``: an unloaded model loads again on its first call, and the inventory records no row for a
model with no version on disk, so a row is a built model (the readiness rule of plan section 6.6).

A model turned off in the server settings turns off the features that call it (``model_turned_off``); a model
that is not built is said first, since turning it on would not help.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config import get_settings
from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER, faces_enabled
from src.config.footprint import footprint, value
from src.config.frame_engine import card_position
from src.config.installed_tiers import TIER_ORDER, installed_tiers
from src.config.plate_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL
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
from src.services.server_settings import store as server_settings_store


if TYPE_CHECKING:
    from collections.abc import Callable


# Every catalog row of the local VLM needs 15 GB or more (plan section 6.5).
LOCAL_VLM_MIN_MEMORY_MIB: Final = 15 * 1024
_BUILT_STATES: Final = frozenset({'ready', 'loading', 'unloading', 'unavailable'})


@dataclass(frozen=True)
class Facts:
    """What the rules read."""

    footprint: str
    tiers: tuple[str, ...] | None
    gpu: CapabilityGpu | None
    built_models: frozenset[str]
    endpoint_configured: bool
    faces_enabled: bool
    video_analyse: bool
    turned_off: frozenset[str] = frozenset()


LABELS: Final[dict[CapabilityFeatureName, str]] = {
    'video_analysis': 'Video analysis',
    'local_vlm': 'Local labeling model',
    'photo_lookup': 'What is this?',
    'training': 'Training',
    'slideshow_render': 'Slideshow videos',
    'workspaces': 'Workspaces',
    'faces': 'Faces',
    'copy_text': 'Copy text from photos',
    'plate_text': 'Plate text',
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


def _tier_command(missing: str, tiers: tuple[str, ...] | None) -> str:
    wanted = {*(tiers or ()), missing}
    ordered = sorted(wanted, key=lambda t: TIER_ORDER.index(t) if t in TIER_ORDER else 99)
    return f'run the installer again with --tiers {",".join(ordered)}'


def _tier_missing(tiers: tuple[str, ...] | None, tier: str) -> bool:
    return tiers is not None and tier not in tiers


def _models_missing(facts: Facts, models: list[str]) -> list[str]:
    return [m for m in models if m not in facts.built_models]


def _turned_off_words(label: str, models: list[str]) -> str:
    return f'{label} needs {", ".join(models)}, turned off on this server. Turn it on under Models.'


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
    off = [m for m in models if m in facts.turned_off]
    if off:
        return _off(name, 'model_turned_off', _turned_off_words(label, off))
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
    if _tier_missing(facts.tiers, 'vlm'):
        return _off(
            name,
            'tier_off',
            f'The local labeling model is not installed: {_tier_command("vlm", facts.tiers)}.',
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
    if _tier_missing(facts.tiers, 'trainer'):
        return _off(
            name,
            'tier_off',
            f'Training is not installed: {_tier_command("trainer", facts.tiers)}.',
        )
    if facts.footprint == 'tiny':
        return _off(
            name,
            'footprint_off',
            'Training is off on the tiny footprint, which keeps the card free for photos.',
        )
    return _on(name, 'Models can be trained on a workspace.')


def _slideshow_render_of(
    name_of_footprint: str, tiers: tuple[str, ...] | None
) -> CapabilityFeature:
    name: CapabilityFeatureName = 'slideshow_render'
    if _tier_missing(tiers, 'render'):
        return _off(
            name,
            'tier_off',
            f'Slideshow videos are not installed: {_tier_command("render", tiers)}.',
        )
    if name_of_footprint == 'tiny':
        return _off(
            name,
            'footprint_off',
            'Slideshow videos are off on the tiny footprint, which keeps the card free for photos.',
        )
    return _on(name, 'Memories can be rendered as slideshow videos.')


def slideshow_render_status() -> CapabilityFeature:
    """The ``slideshow_render`` row of this deployment, read from configuration alone."""
    return _slideshow_render_of(footprint(), installed_tiers())


def _slideshow_render(facts: Facts) -> CapabilityFeature:
    return _slideshow_render_of(facts.footprint, facts.tiers)


def _workspaces(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'workspaces'
    if facts.tiers is not None and 'curation' not in facts.tiers:
        return _off(
            name,
            'tier_off',
            'This install has the photo library only. Workspaces for labeling and training need '
            f'the curation tier: {_tier_command("curation", facts.tiers)}.',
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
class PlateTextStatus:
    """Whether plates can be read here, why not, and which readers read them."""

    available: bool
    reason: CapabilityReason | None
    words: str
    reader: Literal['pair', 'ocr_only']


def plate_text_status_of(
    built: frozenset[str], turned_off: frozenset[str] = frozenset()
) -> PlateTextStatus:
    """The plate detector and PP-OCR are needed; the plate reader is not (PP-OCR reads alone, and the
    screen says so). A model of ``turned_off`` is not called."""
    models = get_settings().models
    reads = PLATE_READER_MODEL in built and PLATE_READER_MODEL not in turned_off
    reader: Literal['pair', 'ocr_only'] = 'pair' if reads else 'ocr_only'
    if PLATE_DETECTOR_MODEL not in built:
        return PlateTextStatus(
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
        return PlateTextStatus(
            False,
            'model_not_built',
            f'Plate reading needs {", ".join(missing)}, which this server does not have built. '
            'Install it with: ./openprocessor models install --only ocr',
            reader,
        )
    needed = (PLATE_DETECTOR_MODEL, models.OCR_DET_MODEL, models.OCR_REC_MODEL)
    off = [m for m in needed if m in turned_off]
    if off:
        words = _turned_off_words('Plate reading', off)
        return PlateTextStatus(False, 'model_turned_off', words, reader)
    if reader == 'pair':
        words = 'Plates are found and read by two readers that check each other.'
    elif PLATE_READER_MODEL in built:
        words = 'Plates are found and read by PP-OCR alone: the plate reader is turned off.'
    else:
        words = (
            'Plates are found and read by PP-OCR alone: the plate reader is not installed '
            '(./openprocessor models install --only plate_reader).'
        )
    return PlateTextStatus(True, None, words, reader)


def _plate_text(facts: Facts) -> CapabilityFeature:
    status = plate_text_status_of(facts.built_models, facts.turned_off)
    if status.available:
        return _on('plate_text', status.words)
    assert status.reason is not None
    return _off('plate_text', status.reason, status.words)


def _semantic_search(facts: Facts) -> CapabilityFeature:
    name: CapabilityFeatureName = 'semantic_search'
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


def _model_upload(_facts: Facts) -> CapabilityFeature:
    return _on('model_upload', 'A detector can be uploaded and built into an engine.')


_RULES: Final[tuple[Callable[[Facts], CapabilityFeature], ...]] = (
    _video_analysis,
    _local_vlm,
    _photo_lookup,
    _training,
    _slideshow_render,
    _workspaces,
    _faces,
    _copy_text,
    _plate_text,
    _semantic_search,
    _phone_upload,
    _model_upload,
)


def features(facts: Facts) -> list[CapabilityFeature]:
    """One row per feature, in the fixed order of ``CapabilityFeatureName``."""
    return [rule(facts) for rule in _RULES]


def built_models(states: set[tuple[str, str]]) -> frozenset[str]:
    """The models a server serves or can load: every one it reports in a built state."""
    return frozenset(model for model, state in states if state in _BUILT_STATES)


async def plate_text_status() -> PlateTextStatus:
    """The plate-reading status of this deployment: one read of the serving inventory."""
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'plate reading status: the serving inventory'),
    ):
        states = await session.run_sync(serving_reports.model_states)
        settings = await server_settings_store.read(session)
    return plate_text_status_of(built_models(states), frozenset(settings.models.turned_off))


async def _read_facts() -> Facts:
    name = footprint()
    async with (
        async_session_factory()() as session,
        deployment_tx(session, 'system capabilities: the serving inventory and the card'),
    ):
        states = await session.run_sync(serving_reports.model_states)
        cards = await session.run_sync(
            lambda sync: gpu_devices.at_positions(sync, [card_position()])
        )
        settings = await server_settings_store.read(session)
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
        built_models=built_models(states),
        endpoint_configured=await _endpoint_configured(),
        faces_enabled=faces_enabled(),
        video_analyse=VideoEngineSettings.from_env().analyse == 'on',
        turned_off=frozenset(settings.models.turned_off),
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
    'PlateTextStatus',
    'SystemCapabilities',
    'built_models',
    'features',
    'plate_text_status',
    'plate_text_status_of',
    'slideshow_render_status',
    'system_capabilities',
]
