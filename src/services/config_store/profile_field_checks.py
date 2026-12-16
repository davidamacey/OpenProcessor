"""Region-profile checks that need no network: name, field decode and ranges, text
reading mode, display names, parent classes and the candidate source."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from src.config.box_limit import MAX_BOXES_PER_ITEM
from src.config.detection_profile import TEXT_RECOGNIZERS, TEXT_VOTE_BASES, TEXT_VOTE_METHODS
from src.config.env import env_str
from src.domain.region_text import confusables_issue
from src.domain.text_consensus import TEXT_READER_MODES
from src.services.config_store.pack_validation import NAME_RE, RESERVED_NAMES
from src.services.config_store.profile_issues import region_issue as _issue
from src.services.labeling.vlm_endpoints import vlm_configured


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.config import DetectionProfile
    from src.schemas.curation.config_common import ValidationIssue

    RepositoryIndexFn = Callable[[], Awaitable[list[dict[str, Any]]]]
    SegmenterHealthFn = Callable[[], Awaitable[tuple[str, str | None]]]


#: Inclusive numeric ranges (any_domain_plan.md §4.3); also feeds the
#: ``/region_profiles/schema`` rows' ``min``/``max`` (§7.3) -- one table.
PROFILE_FIELD_RANGES: dict[str, tuple[float, float]] = {
    'confidence_floor': (0.0, 1.0),
    'text_crop_margin': (0.0, 1.0),
    'batch_limit': (1, 256),
    'input_size': (32, 2048),
    # Never above what one item may hold (src/config/box_limit.py).
    'max_regions_per_item': (1, min(64, MAX_BOXES_PER_ITEM)),
    # (0, 1] -- exclusive 0, checked separately below.
    'region_nms_iou': (0.0, 1.0),
    'gate_hit_window': (1, 1000),
    'gate_hit_miss_threshold': (1, 1000),
    'gate_hit_sample_floor': (0.0, 1.0),
    'text_confident_char_min': (0.0, 1.0),
    'text_vote_window_s': (0.0, 3600.0),
    'text_vote_min_frames': (2, 64),
    'item_text_min_confidence': (0.0, 1.0),
}
_MULTIPLE_OF_32_FIELDS = ('input_size',)

_TEXT_READING_MODES = frozenset({'vlm', 'vlm_then_ocr', 'both'})
_OCR_NEEDING_MODES = frozenset({'ocr', 'vlm_then_ocr', 'both'})
_DEFAULT_TEXT_FIELDS = (
    'text_crop_margin',
    'text_crop_min_height',
    'text_min_height_ratio',
    'text_border_margin',
    'text_uppercase',
    'text_charset',
    'text_join',
    'text_len_min',
    'text_len_max',
    'text_stopwords',
    'text_min_confidence',
    'text_format',
    'text_placeholders',
    'text_reject_sequences',
    'text_confusables',
    'text_confident_char_min',
    'text_vote_method',
    'text_vote_basis',
    'text_vote_window_s',
    'text_vote_min_frames',
)


def _check_name(name: str | None, *, existing_names: frozenset[str]) -> list[ValidationIssue]:
    if name is None:
        return []
    if not NAME_RE.match(name):
        return [_issue('profile_name_invalid', 'error', f'{name!r} is not a valid profile name')]
    issues = []
    if name in RESERVED_NAMES:
        issues.append(_issue('profile_name_reserved', 'error', f'{name!r} is a reserved name'))
    if name in existing_names:
        issues.append(_issue('name_conflict', 'error', f'{name!r} is already taken'))
    return issues


def _decode(
    name: str | None, body: dict[str, Any]
) -> tuple[DetectionProfile | None, list[ValidationIssue]]:
    from src.services.detection.profile_registry import region_profile_from_dict

    try:
        profile = region_profile_from_dict({**body, 'name': name or 'draft'}, source='validate')
    except ValueError as exc:
        msg = str(exc)
        code = 'profile_field_unknown' if 'unknown field' in msg else 'profile_field_type'
        return None, [_issue(code, 'error', msg)]
    if profile.region_class_name and not NAME_RE.match(profile.region_class_name):
        return profile, [
            _issue(
                'region_class_name_invalid',
                'error',
                f'{profile.region_class_name!r} is not a valid region class name',
                field='region_class_name',
            )
        ]
    return profile, []


def _check_ranges(profile: DetectionProfile) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for field, (lo, hi) in PROFILE_FIELD_RANGES.items():
        value = getattr(profile, field)
        low = lo
        if field == 'region_nms_iou' and value <= 0:
            issues.append(
                _issue(
                    'profile_field_range',
                    'error',
                    f'{field} must be in (0, {hi}]',
                    field=field,
                    detail={'min': lo, 'max': hi, 'value': value},
                )
            )
            continue
        if not (low <= value <= hi):
            issues.append(
                _issue(
                    'profile_field_range',
                    'error',
                    f'{field} must be between {lo} and {hi}',
                    field=field,
                    detail={'min': lo, 'max': hi, 'value': value},
                )
            )
    issues.extend(
        _issue(
            'profile_field_range',
            'error',
            f'{field} must be a multiple of 32',
            field=field,
            detail={'value': getattr(profile, field)},
        )
        for field in _MULTIPLE_OF_32_FIELDS
        if getattr(profile, field) % 32 != 0
    )
    if profile.gate_hit_miss_threshold > profile.gate_hit_window:
        issues.append(
            _issue(
                'profile_field_range',
                'error',
                'gate_hit_miss_threshold cannot exceed gate_hit_window',
                field='gate_hit_miss_threshold',
                detail={
                    'value': profile.gate_hit_miss_threshold,
                    'window': profile.gate_hit_window,
                },
            )
        )
    lo_frac, hi_frac = profile.auto_confirm_area_frac
    if not (0 <= lo_frac < hi_frac <= 1):
        issues.append(
            _issue(
                'profile_field_range',
                'error',
                'auto_confirm_area_frac must satisfy 0 <= min < max <= 1',
                field='auto_confirm_area_frac',
                detail={'value': list(profile.auto_confirm_area_frac)},
            )
        )
    fill = profile.letterbox_fill
    if len(fill) != 3 or not all(isinstance(c, int) and 0 <= c <= 255 for c in fill):
        issues.append(
            _issue(
                'profile_field_range',
                'error',
                'letterbox_fill must be 3 integers in 0..255',
                field='letterbox_fill',
                detail={'value': list(fill)},
            )
        )
    return issues


def _check_recogniser(profile: DetectionProfile) -> list[ValidationIssue]:
    """``text_recognizer`` is a known value and the line reader's model and version go with it."""
    if profile.text_recognizer not in TEXT_RECOGNIZERS:
        return [
            _issue(
                'profile_field_range',
                'error',
                f'{profile.text_recognizer!r} is not one of {sorted(TEXT_RECOGNIZERS)}',
                field='text_recognizer',
                detail={'allowed': sorted(TEXT_RECOGNIZERS), 'value': profile.text_recognizer},
            )
        ]
    named = [
        f for f in ('text_line_reader_model', 'text_line_reader_version') if getattr(profile, f)
    ]
    if profile.text_recognizer in ('line_reader', 'pair'):
        issues = [
            _issue(
                'profile_field_range',
                'error',
                f'text_recognizer is {profile.text_recognizer}, so {f} is required',
                field=f,
                detail={'value': ''},
            )
            for f in ('text_line_reader_model', 'text_line_reader_version')
            if f not in named
        ]
        if profile.text_recognizer == 'pair':
            issues += _check_pair(profile)
        return issues
    if named:
        return [
            _issue(
                'text_fields_ignored',
                'warning',
                'text_recognizer is ocr; the line reader fields have no effect',
                detail={'fields': named},
            )
        ]
    return []


def _check_pair(profile: DetectionProfile) -> list[ValidationIssue]:
    """A ``pair`` profile reads with the two readers only (a VLM reading has no place in the pair's
    agreement, so ``text_reader`` is ``ocr``), and its tier comes from their agreement."""
    issues = []
    if profile.text_reader != 'ocr':
        issues.append(
            _issue(
                'profile_field_range',
                'error',
                f'text_recognizer is pair, so text_reader must be ocr, not {profile.text_reader}',
                field='text_reader',
                detail={'allowed': ['ocr'], 'value': profile.text_reader},
            )
        )
    if profile.text_confident_char_min:
        issues.append(
            _issue(
                'text_fields_ignored',
                'warning',
                'text_recognizer is pair; text_confident_char_min has no effect '
                '(the tier comes from the two readers agreeing)',
                detail={'fields': ['text_confident_char_min']},
            )
        )
    return issues


def _check_vote(profile: DetectionProfile) -> list[ValidationIssue]:
    """``text_vote_method`` and ``text_vote_basis`` are known values."""
    issues: list[ValidationIssue] = []
    for field, allowed in (
        ('text_vote_method', TEXT_VOTE_METHODS),
        ('text_vote_basis', TEXT_VOTE_BASES),
    ):
        value = getattr(profile, field)
        if value not in allowed:
            issues.append(
                _issue(
                    'profile_field_range',
                    'error',
                    f'{value!r} is not one of {sorted(allowed)}',
                    field=field,
                    detail={'allowed': sorted(allowed), 'value': value},
                )
            )
    return issues


def _check_text_mode(profile: DetectionProfile) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if profile.text_reader not in TEXT_READER_MODES:
        issues.append(
            _issue(
                'text_reader_invalid',
                'error',
                f'{profile.text_reader!r} is not one of {sorted(TEXT_READER_MODES)}',
                field='text_reader',
            )
        )
        return issues
    issues += _check_recogniser(profile)
    issues += _check_vote(profile)
    for field in ('text_charset', 'text_format', 'text_pattern'):
        value = getattr(profile, field)
        if not value:
            continue
        try:
            re.compile(value)
        except re.error as exc:
            issues.append(_issue('text_regex_invalid', 'error', f'{field}: {exc}', field=field))
    bad_map = confusables_issue(profile.text_confusables, profile.text_charset)
    if bad_map is not None:
        issues.append(
            _issue('text_confusables_invalid', 'error', bad_map, field='text_confusables')
        )
    if profile.text_reader == 'none':
        non_default = [
            f
            for f in _DEFAULT_TEXT_FIELDS
            if getattr(profile, f) != getattr(type(profile)(name='_ref'), f)
        ]
        if non_default:
            issues.append(
                _issue(
                    'text_fields_ignored',
                    'warning',
                    'text_reader is none; these fields have no effect',
                    detail={'fields': non_default},
                )
            )
        return issues
    if profile.text_reader in _TEXT_READING_MODES and not vlm_configured():
        issues.append(
            _issue('vlm_not_configured', 'warning', 'no VLM is configured; falls back to OCR')
        )
    return issues


def _needs_ocr_models(profile: DetectionProfile) -> bool:
    if profile.text_reader == 'none':
        return False
    return profile.text_reader in _OCR_NEEDING_MODES or (
        profile.text_reader == 'vlm' and not vlm_configured()
    )


def _check_display(profile: DetectionProfile) -> list[ValidationIssue]:
    issues = []
    if not profile.display_name or not profile.display_name_singular:
        issues.append(
            _issue(
                'display_name_missing',
                'warning',
                "display_name / display_name_singular empty; the UI falls back to 'Regions'/'Region'",
            )
        )
    return issues


def _check_parent_classes(
    profile: DetectionProfile, *, class_names: frozenset[str] | None
) -> list[ValidationIssue]:
    if class_names is None:
        return []
    return [
        _issue(
            'parent_class_unknown',
            'warning',
            f'parent class {name!r} is not in the registry (allowed for a proposal name)',
            field='parent_classes',
            detail={'class_name': name},
        )
        for name in sorted(profile.parent_classes)
        if name not in class_names
    ]


def _check_candidate_source(profile: DetectionProfile) -> list[ValidationIssue]:

    configured = bool(env_str('OP_SEGMENTER_URL'))
    if not profile.detector_model and (not profile.segmenter_text_prompt or not configured):
        return [
            _issue(
                'no_candidate_source',
                'error',
                'no detector and no usable segmenter leg -- this profile can never produce a box',
            )
        ]
    return []
