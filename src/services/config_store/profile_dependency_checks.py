"""Region-profile checks that call out: the model repository index (detector and OCR
models) and the segmenter prompt and health."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from sqlalchemy.exc import SQLAlchemyError

from src.clients.model_adapters import FUSED_OUTPUT, is_fused_shape
from src.config.env import env_str
from src.db.repos.classes import ClassRegistryError
from src.services.config_store.profile_field_checks import _needs_ocr_models
from src.services.config_store.profile_issues import IssueBuilder, region_issue as _issue
from src.services.detection.segmenter_state import takes_work
from src.services.models.model_readiness import installed_models, ocr_input_problem


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.config import DetectionProfile
    from src.schemas.curation.config_common import ValidationIssue

    RepositoryIndexFn = Callable[[], Awaitable[list[dict[str, Any]]]]
    SegmenterHealthFn = Callable[[], Awaitable[tuple[str, str | None]]]
    ModelConfigFn = Callable[[str], Awaitable[dict[str, Any] | None]]

# The tensor the region and ingest detectors read; a model without it yields no box.
DETECTOR_OUTPUT = FUSED_OUTPUT


def declared_outputs(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """The outputs of a model's configuration with their ``dims`` (int64 as strings, no batch axis)."""
    return {
        str(o.get('name', '')): tuple(int(d) for d in o.get('dims', []))
        for o in config.get('output', [])
    }


async def _frame_engine_state(
    get_repository_index: RepositoryIndexFn,
) -> tuple[bool, dict[str, str], frozenset[str]]:
    """``(reachable, state by model, installed models)`` of the frame engine's repository index."""
    try:
        index = await get_repository_index()
    except (httpx.HTTPError, OSError, TimeoutError, RuntimeError):
        return False, {}, frozenset()
    states = {entry['name']: entry.get('state', '') for entry in index if 'name' in entry}
    return True, states, installed_models(index)


async def _check_detector(
    profile: DetectionProfile,
    *,
    frame_engine_reachable: bool,
    states: dict[str, str],
    installed: frozenset[str],
    for_activation: bool,
    project_slug: str | None,
    get_model_config: ModelConfigFn,
) -> list[ValidationIssue]:
    name = profile.detector_model
    if not name:
        return []
    issues: list[ValidationIssue] = []
    from src.services.training.model_classes import (
        is_model_shared,
        model_class_mapping,
        model_owner_project,
    )
    from src.services.training.promoted_models import is_promoted, project_owns_model

    if project_slug is not None and not await project_owns_model(name):
        owner = await model_owner_project(name)
        if owner is not None:
            if not await is_model_shared(name, project_slug):
                issues.append(
                    _issue(
                        'detector_model_not_shared',
                        'error',
                        f'{name!r} belongs to project {owner!r} and is not shared',
                        field='detector_model',
                        detail={'project': owner},
                    )
                )
            else:
                issues.append(
                    _issue(
                        'detector_model_other_project',
                        'warning',
                        f'{name!r} is shared from project {owner!r}',
                        field='detector_model',
                        detail={'project': owner},
                    )
                )
                try:
                    from src.services.curation.registry_access import current_registry

                    mapping = await model_class_mapping(
                        name, (await current_registry()).classes, project=project_slug
                    )
                    if mapping.unmapped:
                        issues.append(
                            _issue(
                                'detector_model_classes_unmapped',
                                'warning',
                                f"{name!r} has classes unmapped in this project's registry",
                                field='detector_model',
                                detail={'unmapped': list(mapping.unmapped)},
                            )
                        )
                except (ClassRegistryError, SQLAlchemyError) as exc:  # pragma: no cover - defensive
                    from src.core.logging import get_logger

                    get_logger(__name__).warning(
                        'profile_validation_class_mapping_failed', model=name, error=str(exc)
                    )

    promoted = await is_promoted(name)
    if not frame_engine_reachable:
        code = 'frame_engine_unreachable'
        severity = 'error' if for_activation else 'warning'
        issues.append(
            _issue(code, severity, 'The frame engine is unreachable', field='detector_model')
        )
    elif name not in states and not promoted:
        issues.append(
            _issue(
                'detector_model_not_found',
                'error',
                f'{name!r} is not in the model repository and not promoted',
                field='detector_model',
                detail={'available': sorted(states)},
            )
        )
    elif name in states and states[name] != 'READY' and name not in installed:
        severity = 'error' if for_activation else 'warning'
        issues.append(
            _issue(
                'detector_model_not_ready',
                severity,
                f'{name!r} cannot be loaded (state={states.get(name)!r})',
                field='detector_model',
            )
        )
    elif name in states:
        issues.extend(await _check_detector_output(name, for_activation, get_model_config))
    return issues


async def _check_detector_output(
    name: str, for_activation: bool, get_model_config: ModelConfigFn
) -> list[ValidationIssue]:
    """An installed detector, loaded or not, must declare the fused ``[300, 6]`` ``output0`` tensor the detectors
    request. A model without ``output0`` would end every item ``no_region_box`` (#362); a model
    that declares another head (a raw anchors head ``[5, N]``, or a missing shape) is refused
    on every save, not only on activation, with the export command. Unreadable config fails
    closed."""
    config = await get_model_config(name)
    severity = 'error' if for_activation else 'warning'
    if config is None:
        message = f'the configuration of {name!r} could not be read from the frame engine'
    else:
        declared = declared_outputs(config)
        if DETECTOR_OUTPUT not in declared:
            message = (
                f'{name!r} has no {DETECTOR_OUTPUT!r} output (outputs: {sorted(declared)}); '
                f'the region detector reads {DETECTOR_OUTPUT!r}'
            )
            return [_issue('detector_model_unusable', severity, message, field='detector_model')]
        dims = list(declared[DETECTOR_OUTPUT])
        if is_fused_shape(dims):
            return []
        message = (
            f'{name!r} declares {DETECTOR_OUTPUT!r} as {dims}, not the fused [300, 6] detection '
            'tensor; upload the model again (a stock detector: ./openprocessor models install --only yolo)'
        )
        severity = 'error'
    return [_issue('detector_model_unusable', severity, message, field='detector_model')]


async def _check_ocr_models(
    profile: DetectionProfile,
    *,
    frame_engine_reachable: bool,
    states: dict[str, str],
    installed: frozenset[str],
    for_activation: bool,
    get_model_config: ModelConfigFn,
) -> list[ValidationIssue]:
    """The text models are installed (each loads on its next use) and take the UINT8 pixels the engine sends
    them: a float build loads and then fails every text call, so it is refused here."""
    if not _needs_ocr_models(profile):
        return []
    issues: list[ValidationIssue] = []
    if not frame_engine_reachable:
        severity = 'error' if for_activation else 'warning'
        issues.append(
            _issue(
                'frame_engine_unreachable',
                severity,
                'The frame engine is unreachable',
                field='text_reader',
            )
        )
        return issues
    from src.services.engine_inference import OCR_DETECTOR

    # The text runs on the engine's detector and on the recogniser the profile names, or on the
    # one line reader it names (a missing name is the field check's error).
    models: tuple[tuple[str, str], ...]
    if profile.text_recognizer == 'line_reader':
        models = ((profile.text_line_reader_model, 'text_line_reader_model'),)
    else:
        models = ((profile.ocr_rec_model, 'ocr_rec_model'), (OCR_DETECTOR, 'text_reader'))
        if not profile.ocr_rec_model:
            issues.append(
                _issue(
                    'ocr_model_not_found',
                    'error',
                    'the profile reads text but names no OCR recognizer (ocr_rec_model is empty)',
                    field='ocr_rec_model',
                )
            )
    reader = profile.text_line_reader_model
    if profile.text_recognizer == 'pair' and reader:
        # The one model that may be absent: the pair then reads with PP-OCR alone.
        if reader in installed:
            models += ((reader, 'text_line_reader_model'),)
        else:
            issues.append(
                _issue(
                    'reader_missing',
                    'warning',
                    f'{reader!r} is not installed; the profile reads with PP-OCR alone '
                    '(./openprocessor models install --only plate_reader)',
                    field='text_line_reader_model',
                )
            )
    for name, field in models:
        if not name:
            continue
        if name not in states:
            issues.append(
                _issue(
                    'ocr_model_not_found',
                    'error',
                    f'{name!r} is not in the model repository',
                    field=field,
                    detail={'available': sorted(states)},
                )
            )
        elif states[name] != 'READY' and name not in installed:
            severity = 'error' if for_activation else 'warning'
            issues.append(
                _issue('ocr_model_not_ready', severity, f'{name!r} cannot be loaded', field=field)
            )
        else:
            issues.extend(await _check_ocr_input(name, field, for_activation, get_model_config))
    return issues


async def _check_ocr_input(
    name: str, field: str, for_activation: bool, get_model_config: ModelConfigFn
) -> list[ValidationIssue]:
    config = await get_model_config(name)
    problem = ocr_input_problem(config, name)
    if problem is None:
        return []
    # An unreadable configuration warns on a save (as for a detector); a readable float input never works.
    severity = 'error' if config is not None or for_activation else 'warning'
    return [_issue('ocr_model_unusable', severity, problem, field=field)]


def check_segmenter_prompt_text(
    text_prompt: str,
    *,
    sole_leg: bool,
    issue: IssueBuilder,
    field: str = 'segmenter_text_prompt',
) -> list[ValidationIssue]:
    """The text-prompt-only checks: served alone by
    ``POST /region_profiles/validate_segmenter_prompt`` and applied to every
    open-vocabulary target prompt (``field`` names where the prompt lives). Shared by
    validators with different bypass sets, so the caller's ``issue`` builds every issue."""
    if not text_prompt:
        severity = 'error' if sole_leg else 'warning'
        return [issue('segmenter_prompt_empty', severity, f'{field} is empty', field=field)]
    issues = []
    if len(text_prompt) > 200:
        issues.append(
            issue('segmenter_prompt_too_long', 'error', f'{field} exceeds 200 chars', field=field)
        )
    if len(text_prompt.split(',')) > 8:
        issues.append(
            issue(
                'segmenter_prompt_too_many_phrases',
                'error',
                'more than 8 comma-separated phrases',
                field=field,
            )
        )
    if '\n' in text_prompt:
        issues.append(
            issue('segmenter_prompt_multiline', 'error', f'{field} has multiple lines', field=field)
        )
    return issues


async def _check_segmenter(
    profile: DetectionProfile,
    *,
    for_activation: bool,
    segmenter_health: SegmenterHealthFn | None,
) -> list[ValidationIssue]:
    issues = check_segmenter_prompt_text(
        profile.segmenter_text_prompt, sole_leg=not profile.detector_model, issue=_issue
    )
    configured = bool(env_str('OP_SEGMENTER_URL'))
    if profile.segmenter_text_prompt and not configured:
        issues.append(
            _issue(
                'segmenter_not_configured',
                'warning',
                'No segmenter is set up, so tests and passes cannot run. Ask whoever runs this installation to set one up.',
            )
        )
    elif profile.segmenter_text_prompt and configured and segmenter_health is not None:
        try:
            status, last_error = await segmenter_health()
        except (httpx.HTTPError, OSError, ValueError) as exc:
            status, last_error = 'unavailable', str(exc)
        if not takes_work(status):
            severity = 'error' if for_activation else 'warning'
            issues.append(
                _issue(
                    'segmenter_unreachable',
                    severity,
                    last_error or 'segmenter is unreachable',
                )
            )
    return issues
