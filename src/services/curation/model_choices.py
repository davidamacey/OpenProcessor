"""Every model a user can (or cannot yet) choose, served uniformly in
``GET /config/vocabulary`` ``model_choices``.

Each row is built from the live source it describes (the Triton index, the
promoted list, the active profile, the ingest env, the endpoint registry,
the curation config's embedding dimensions), never from a constant, so the
UI renders one table and never hardcodes a role. ``settable`` rows say how
to change them (``settable_via``); the rest say why not (``reason``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import get_curation_config
from src.config.env import env_optional_str, env_str
from src.config.faces import faces_enabled
from src.config.settings import TritonModelConfig
from src.domain.display_names import model_display_name
from src.services.curation.ingest_detector import IngestProfiles, project_ingest_profiles


if TYPE_CHECKING:
    from src.config.detection_profile import DetectionProfile


def _choice(value: str, labels: dict[str, str] | None = None) -> dict[str, str]:
    return {'id': value, 'label': (labels or {}).get(value) or model_display_name(value)}


def _row(
    role: str,
    label: str,
    scope: str,
    current: str | None,
    *,
    settable: bool,
    settable_via: str | None = None,
    reason: str | None = None,
    choices: list[str] | None = None,
    choice_labels: dict[str, str] | None = None,
    dims: int | None = None,
    current_label: str | None = None,
) -> dict[str, Any]:
    return {
        'role': role,
        'label': label,
        'scope': scope,
        'current': current,
        'current_label': current_label or (model_display_name(current) if current else None),
        'dims': dims,
        'choices': [_choice(c, choice_labels) for c in (choices or [])],
        'settable': settable,
        'settable_via': settable_via,
        'reason': reason,
    }


def _ingest_row(
    role: str, label: str, current: str | None, ingest: IngestProfiles, env_name: str
) -> dict[str, Any]:
    """An ingest detector row. A project's active ingest profile overrides the
    environment, so then the row is project-scoped and changed by activating a
    profile; otherwise it is deployment configuration."""
    if ingest.source == 'stored' and ingest.ref is not None:
        return _row(
            role,
            label,
            'config_store',
            current,
            settable=True,
            settable_via='Activate an ingest profile on Settings, Ingest policy',
            reason=f'Set by the active ingest profile {ingest.ref[0]!r}.',
        )
    return _row(
        role,
        label,
        'deployment',
        current,
        settable=False,
        settable_via=env_name,
        reason='Ingest detectors belong to the installation; changing one needs a restart.',
    )


def _later_detector_rows(
    later: list[DetectionProfile], ingest: IngestProfiles
) -> list[dict[str, Any]]:
    """One row per detector after the first; a single empty row when there is none, so the
    table always shows where a second detector would be set."""
    env_name = 'Set when this installation is configured; a restart applies it'
    if not later:
        return [
            _ingest_row(
                'secondary_classifier', 'Secondary classifier (ingest)', None, ingest, env_name
            )
        ]
    return [
        _ingest_row(
            'secondary_classifier' if n == 1 else f'secondary_classifier_{n}',
            'Secondary classifier (ingest)' if n == 1 else f'Secondary classifier {n} (ingest)',
            extra.detector_model or extra.name,
            ingest,
            env_name,
        )
        for n, extra in enumerate(later, start=1)
    ]


def _vlm_rows() -> list[dict[str, Any]]:

    from src.services.config_store import get_global_config_store
    from src.services.labeling.vlm_catalog import (
        gpu_total_gb_from_env,
        load_catalog,
        local_vlm_status,
    )
    from src.services.labeling.vlm_endpoints import (
        VlmEndpointUnavailableError,
        active_vlm_endpoint,
        available_vlm_endpoints,
        get_vlm_endpoint,
    )

    try:
        active = active_vlm_endpoint()
    except VlmEndpointUnavailableError:
        active = None
    endpoints = available_vlm_endpoints()
    catalog = load_catalog()
    local_name = env_str('OP_LOCAL_VLM_ENDPOINT')
    local_endpoint = get_vlm_endpoint(local_name) if local_name else None
    probe = local_endpoint.last_probe if local_endpoint else None
    status = local_vlm_status(
        endpoint_name=local_name if local_endpoint else '',
        served_model=local_endpoint.body.model if local_endpoint else None,
        served_root=probe.root if probe else None,
        served_max_model_len=probe.max_model_len if probe else None,
        desired=get_global_config_store().current.local_vlm_desired,
        gpu_total_gb=gpu_total_gb_from_env(env_optional_str('OP_LOCAL_VLM_GPU_TOTAL_MIB')),
    )
    served = status['served'] or {}
    return [
        _row(
            'vlm',
            'VLM endpoint',
            'config_store',
            active.name if active else None,
            settable=True,
            settable_via='Activate an endpoint on Settings, Models and VLM, or pick one for a single run',
            current_label=active.display_name if active else None,
            choices=[e.name for e in endpoints],
            choice_labels={e.name: e.display_name for e in endpoints},
        ),
        _row(
            'local_vlm_model',
            'Local VLM model',
            'deployment',
            served.get('catalog_id'),
            current_label=next(
                (e.display_name for e in catalog if e.id == served.get('catalog_id')), None
            ),
            settable=bool(status['configured']),
            settable_via='Pick a model on Settings, Models and VLM; the model service then needs a restart on the host',
            reason=(
                None if status['configured'] else 'This deployment has no in-compose VLM to switch.'
            ),
            choices=[e.id for e in catalog],
            choice_labels={e.id: e.display_name for e in catalog},
        ),
    ]


def build_model_choices(
    *, detector_ids: list[str], ocr_rec_ids: list[str], promoted_ids: list[str]
) -> list[dict[str, Any]]:
    """The full table. ``detector_ids`` are the selectable detection models
    (the Triton index plus promoted models), ``ocr_rec_ids`` the OCR
    recognition models, ``promoted_ids`` the promoted (trained) models."""
    from src.services.detection.profile_registry import get_active_region_profile
    from src.services.training.profiles import get_profiles

    config = get_curation_config()
    profile = get_active_region_profile()
    ingest = project_ingest_profiles()
    primary, *later = ingest.detectors
    sizes = sorted({str(p['model_size']) for p in get_profiles() if p.get('model_size')})
    return [
        _row(
            'detect_model',
            'Detector (per request)',
            'per_request',
            TritonModelConfig.YOLO_MODEL,
            settable=True,
            settable_via='Chosen by the caller for each request',
            choices=detector_ids,
        ),
        _ingest_row(
            'item_detector',
            'Item detector (ingest)',
            primary.detector_model or primary.name,
            ingest,
            'Set when this installation is configured; a restart applies it',
        ),
        *_later_detector_rows(later, ingest),
        _row(
            'region_detector',
            'Region detector',
            'region_profile',
            profile.detector_model if profile is not None else None,
            settable=True,
            settable_via='Set in the region profile on Settings, Region profiles',
            choices=detector_ids,
        ),
        _row(
            'region_segmenter',
            'Region segmenter',
            'deployment',
            profile.segmenter_name if profile is not None else None,
            settable=False,
            settable_via='Set when this software is installed; the prompt is set per region profile',
            reason='One segmenter service backs this installation; its prompt is set per profile.',
        ),
        _row(
            'region_ocr',
            'Region text (OCR)',
            'region_profile',
            profile.ocr_rec_model if profile is not None else None,
            settable=True,
            settable_via='Set in the region profile on Settings, Region profiles',
            choices=ocr_rec_ids,
        ),
        *_vlm_rows(),
        _row(
            'item_embedding',
            'Item embeddings',
            'deployment',
            TritonModelConfig.PE_CROP_MODEL,
            settable=False,
            dims=config.encoder_embedding_dim,
            reason=(
                'Changing it changes the vector size, so every photo would have to be '
                'indexed and clustered again. This cannot be changed here.'
            ),
        ),
        _row(
            'search_embedding',
            'Search embeddings',
            'deployment',
            TritonModelConfig.CLIP_IMAGE_MODEL,
            settable=False,
            dims=config.embedding_dim,
            reason=(
                'Changing it changes the vector size, so every photo would have to be '
                'indexed again. This cannot be changed here.'
            ),
        ),
        _row(
            'face_models',
            'Face models',
            'deployment',
            f'{TritonModelConfig.FACE_DETECT_MODEL} + {TritonModelConfig.ARCFACE_MODEL}'
            if faces_enabled()
            else None,
            current_label=(
                f'{model_display_name(TritonModelConfig.FACE_DETECT_MODEL)} + '
                f'{model_display_name(TritonModelConfig.ARCFACE_MODEL)}'
            )
            if faces_enabled()
            else None,
            settable=False,
            reason='Faces run a fixed detection + recognition pipeline.'
            if faces_enabled()
            else 'Face models are switched off for this installation.',
        ),
        _row(
            'training_size',
            'Training model size',
            'per_run',
            None,
            settable=True,
            settable_via='Chosen when you start a training run on Train',
            choices=sizes,
        ),
        _row(
            'bakeoff_models',
            'Bake-off models',
            'per_run',
            None,
            settable=True,
            settable_via='Chosen when you start a comparison on Bake-off',
            choices=promoted_ids,
        ),
    ]


__all__ = ['build_model_choices']
