"""Validation of an ``ingest_profile`` (name, body shape, and for activation the
served models it names).

Shape is checked on every save; servability only when activating (a saved
profile may name a model that is not loaded yet, as a region profile can). The
entries must serve the fused ``[300, 6]`` detection tensor ingest reads (an engine
exported before that contract is refused with the export command): every detector answers fused rows, with
the suppression inside the model's own program.
The list holds 1 to ``OP_INGEST_MAX_DETECTORS`` entries, no served model name twice. ``force`` bypasses only a frame engine
outage (``frame_engine_unreachable``, which may be stale); a model that cannot be loaded
or lacks the outputs is never bypassable. A model that is installed and not loaded
is servable: it loads on its first use, and the check itself loads nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from tritonclient.utils import InferenceServerException

from src.clients.frame_engine import PROBE_UNDELIVERED, probe_ready
from src.clients.model_adapters import FUSED_OUTPUT, is_fused_shape
from src.config import get_curation_config
from src.schemas.curation.config_common import ValidationReport
from src.schemas.curation.ingest_profile import IngestProfileBody
from src.services.config_store.pack_validation import NAME_RE, RESERVED_NAMES
from src.services.config_store.profile_dependency_checks import declared_outputs
from src.services.config_store.profile_issues import issue_builder
from src.services.models.model_control import ModelControlService
from src.services.models.model_readiness import installed_models


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.schemas.curation.config_common import ValidationIssue


#: Errors ``force: true`` bypasses on activation.
BYPASSABLE_CODES: frozenset[str] = frozenset({'frame_engine_unreachable'})
_issue = issue_builder(BYPASSABLE_CODES)


def taken_message(name: str) -> str:
    from src.services.config_store.ingest_profiles import template_names

    if name in template_names():
        return (
            f'{name!r} is the name of a shipped read-only template; '
            f'pick another name or clone it (POST /ingest_profiles/{name}/clone)'
        )
    return f'{name!r} is already taken'


def _check_name(name: str | None, existing_names: frozenset[str]) -> list[ValidationIssue]:
    if name is None:
        return []
    if not NAME_RE.match(name):
        return [_issue('ingest_profile_name_invalid', 'error', f'{name!r} is not a valid name')]
    issues = []
    if name in RESERVED_NAMES:
        issues.append(
            _issue('ingest_profile_name_reserved', 'error', f'{name!r} is a reserved name')
        )
    if name in existing_names:
        issues.append(_issue('name_conflict', 'error', taken_message(name)))
    return issues


def _path(loc: Sequence[str | int]) -> str:
    """``detectors[0].model`` for the pydantic location ``('detectors', 0, 'model')``."""
    out = ''
    for part in loc:
        out += f'[{part}]' if isinstance(part, int) else f'.{part}' if out else str(part)
    return out


def _error_text(err: Any) -> str:
    """One pydantic error as a sentence; the retired detector ``output`` field says why it is gone."""
    path = _path(err['loc'])
    if err['type'] == 'extra_forbidden' and err['loc'][-1:] == ('output',):
        return (
            f'{path}: the detector output field was retired and raw output is no longer served; '
            'save a new revision without it'
        )
    return f'{path}: {err["msg"]}'


def _shape_issues(body: dict[str, Any]) -> list[ValidationIssue]:
    try:
        IngestProfileBody.model_validate(body)
    except ValidationError as exc:
        return [
            _issue(
                'ingest_profile_field_invalid',
                'error',
                _error_text(err),
                field=_path(err['loc']) or None,
            )
            for err in exc.errors()
        ]
    return []


def invalid_reason(body: dict[str, Any]) -> str | None:
    """Why a stored body no longer reads as an ingest profile, or ``None`` when it does.

    A profile saved by an older release can carry a field since retired (``output: raw``); it is listed
    with this reason instead of failing the list, and refused wherever it would be used."""
    issues = _shape_issues(body)
    return '; '.join(i.message for i in issues) if issues else None


def _list_issues(body: IngestProfileBody) -> list[ValidationIssue]:
    """The rules of the detector list that need more than one entry or a setting."""
    cap = get_curation_config().ingest_max_detectors
    issues: list[ValidationIssue] = []
    if len(body.detectors) > cap:
        issues.append(
            _issue(
                'ingest_profile_field_invalid',
                'error',
                f'{len(body.detectors)} detectors are listed; this deployment allows at most {cap} '
                f'(OP_INGEST_MAX_DETECTORS), because each detector adds a model call to every photo',
                field='detectors',
            )
        )
    seen: set[str] = set()
    for i, spec in enumerate(body.detectors):
        if spec.model in seen:
            issues.append(
                _issue(
                    'ingest_profile_field_invalid',
                    'error',
                    f'{spec.model!r} is listed twice; a served model name appears once '
                    '(versions of one model are separate served model names)',
                    field=f'detectors[{i}].model',
                )
            )
        seen.add(spec.model)
        issues.extend(
            _issue(
                'ingest_profile_field_invalid',
                'error',
                f'{what} {value!r} contains "@", which marks the version in a detector id',
                field=f'detectors[{i}].{what}',
            )
            for what, value in (('model', spec.model), ('version', spec.version))
            if '@' in value
        )
    return issues


async def _output_shapes(pool: Any, model: str) -> dict[str, tuple[int, ...]]:
    """The outputs a loaded model declares; the shape is read for :data:`FUSED_OUTPUT` only."""
    names = await pool.get_model_output_names(model)
    return {
        name: await pool.get_model_output_shape(model, name) if name == FUSED_OUTPUT else ()
        for name in names
    }


async def _unloaded_output_shapes(model: str) -> dict[str, tuple[int, ...]] | str:
    """The outputs in the configuration of a model that is not loaded, or why it cannot be loaded.

    A metadata call would load it, so the repository's own answers are read instead.

    Raises:
        UpstreamError: the engine cannot list its models.
    """
    control = ModelControlService()
    index = await control.get_repository_index()
    if model not in installed_models(index):
        rows = [row for row in index if row.get('name') == model and row.get('version')]
        return str(rows[-1].get('reason') or rows[-1].get('state')) if rows else 'not installed'
    config = await control.get_model_config(model)
    return 'its configuration cannot be read' if config is None else declared_outputs(config)


async def _servable_issues(
    pool: Any, model: str, required: Sequence[str], field: str
) -> list[ValidationIssue]:
    # ``pool.is_model_ready`` reads a call that never arrived as "not ready"; the probe tells them apart.
    readiness = await probe_ready(pool, model)
    if readiness.outcome == PROBE_UNDELIVERED:
        return [
            _issue(
                'frame_engine_unreachable',
                'error',
                f'The frame engine could not be asked about {model!r}: {readiness.error}',
                field=field,
            )
        ]
    try:
        outputs = (
            await _output_shapes(pool, model)
            if readiness.ready
            else await _unloaded_output_shapes(model)
        )
    except (InferenceServerException, OSError, TimeoutError, RuntimeError) as exc:
        return [
            _issue(
                'frame_engine_unreachable',
                'error',
                f'The frame engine could not be asked: {exc}',
                field=field,
            )
        ]
    if isinstance(outputs, str):
        return [
            _issue(
                'detector_model_not_ready',
                'error',
                f'{model!r} is not loaded and cannot be loaded: {outputs}',
                field=field,
            )
        ]
    missing = [name for name in required if name not in outputs]
    if missing:
        return [
            _issue(
                'detector_model_unusable',
                'error',
                f'{model!r} does not serve the outputs ingest reads: {missing}',
                field=field,
            )
        ]
    shape = outputs.get(FUSED_OUTPUT)
    if shape is not None and not is_fused_shape(shape):
        return [
            _issue(
                'detector_model_unusable',
                'error',
                f'{model!r} declares {FUSED_OUTPUT!r} as {list(shape)}, not the fused '
                '[300, 6] detection tensor; upload the model again (a stock detector: '
                './openprocessor models install --only yolo)',
                field=field,
            )
        ]
    return []


async def _activation_issues(spec: IngestProfileBody, pool_provider: Any) -> list[ValidationIssue]:
    try:
        pool = pool_provider()
    except RuntimeError as exc:
        return [
            _issue(
                'frame_engine_unreachable',
                'error',
                f'The frame engine is unavailable: {exc}',
                field='detectors[0].model',
            )
        ]
    issues: list[ValidationIssue] = []
    for i, detector in enumerate(spec.detectors):
        issues.extend(
            await _servable_issues(pool, detector.model, (FUSED_OUTPUT,), f'detectors[{i}].model')
        )
    return issues


async def validate_ingest_profile(
    name: str | None,
    body: dict[str, Any],
    *,
    existing_names: frozenset[str] = frozenset(),
    for_activation: bool = False,
    pool_provider: Any = None,
) -> ValidationReport:
    shape = _shape_issues(body)
    errors = [*_check_name(name, existing_names), *shape]
    if not shape:
        spec = IngestProfileBody.model_validate(body)
        errors.extend(_list_issues(spec))
        if for_activation and not errors:
            errors.extend(await _activation_issues(spec, pool_provider))
    return ValidationReport(
        ok=not errors,
        errors=errors,
        force_allowed=bool(errors) and all(e.code in BYPASSABLE_CODES for e in errors),
    )


__all__ = ['invalid_reason', 'taken_message', 'validate_ingest_profile']
