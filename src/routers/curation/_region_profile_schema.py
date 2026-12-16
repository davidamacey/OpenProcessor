"""``GET /region_profiles/schema``: one row per :class:`DetectionProfile`
field, so a form can render every control with the right widget, range,
group and choice source.

The rows are derived from the dataclass itself (type from the annotation,
default from the field, range from ``PROFILE_FIELD_RANGES``); only the
grouping, the help text and what a field applies to are declared here.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from src.config import DetectionProfile
from src.routers.curation._region_profile_models import (
    AppliesWhen,
    ChoicesFrom,
    FieldType,
    RegionProfileBody,
    RegionProfileChoice,
    RegionProfileFieldSchema,
    RegionProfileGroup,
    RegionProfileSchema,
)
from src.services.config_store.profile_field_checks import PROFILE_FIELD_RANGES


_TYPES: dict[str, FieldType] = {
    'str': 'string',
    'int': 'int',
    'float': 'float',
    'bool': 'bool',
    'tuple[int, int, int]': 'rgb',
    'tuple[float, float]': 'float_pair',
    'frozenset[str]': 'string_list',
    'frozenset[int]': 'int_list',
    'dict[str, str]': 'string_map',
}

GROUPS: tuple[RegionProfileGroup, ...] = (
    RegionProfileGroup(id='identity', label='Name and display'),
    RegionProfileGroup(id='items', label='Which items'),
    RegionProfileGroup(id='detector', label='Detector'),
    RegionProfileGroup(id='segmenter', label='Segmenter'),
    RegionProfileGroup(id='gating', label='Segmenter gating'),
    RegionProfileGroup(id='verify', label='Verification'),
    RegionProfileGroup(id='text', label='Text reading'),
    RegionProfileGroup(id='advanced', label='Advanced'),
)

_CHOICES: dict[str, tuple[ChoicesFrom, RegionProfileChoice | None]] = {
    'detector_model': ('detectors', RegionProfileChoice(id='', label='No detector')),
    'segmenter_name': ('segmenters', None),
    'ocr_rec_model': ('ocr_rec_models', RegionProfileChoice(id='', label='No OCR recognizer')),
    'text_recognizer': ('text_recognizers', None),
    'text_line_reader_model': (
        'ocr_line_reader_models',
        RegionProfileChoice(id='', label='No line reader'),
    ),
    'text_reader': ('text_reader_modes', None),
}

_IDENTITY = ('display_name', 'display_name_singular', 'region_class_name', 'labels_path')
_ITEMS = ('parent_classes', 'assigns_class')
_VERIFY = ('auto_confirm_aspect', 'auto_confirm_area_frac')

#: The fields most profiles set; everything else is tuning.
_CORE = frozenset(
    {
        'display_name',
        'display_name_singular',
        'region_class_name',
        'parent_classes',
        'detector_model',
        'confidence_floor',
        'max_regions_per_item',
        'segmenter_text_prompt',
        'text_reader',
    }
)

_HELP: dict[str, str] = {
    'parent_classes': 'Item classes that get the region stage. Empty means every item.',
    'gate_hit_rate': (
        'Skip the segmenter for an item class that keeps missing; the class is still sampled '
        'so it can recover. Skipped items stay re-runnable.'
    ),
    'detector_model': 'The detection model that proposes boxes. Leave it empty to find regions without one.',
    'confidence_floor': 'Detections scoring below this are dropped.',
    'max_regions_per_item': 'Boxes kept per item. Above 1 enables multi-box regions.',
    'segmenter_text_prompt': 'The words the segmenter looks for, on one short line. Leave it empty to find regions without the segmenter.',
    'text_reader': 'Which reader fills the region text; none stores no text.',
    'text_recognizer': (
        'What reads a region cut: the text detector and recognizer, one model that reads the '
        'whole cut as one line, or both together (the text is the two readings folded, with '
        'whether they agree).'
    ),
    'text_line_reader_model': 'The line reader, when the recognizer is the line reader or both.',
    'text_confusables': (
        'Characters a reader confuses, one per entry (for example O and 0). Used only to '
        'match text; the shown text is never rewritten.'
    ),
    'plate_text': (
        'The regions carry plate text (a registration plate, or any text that can identify '
        "someone or something). The project's plate text mode then decides whether it is read, "
        'stored and shown.'
    ),
    'text_confident_char_min': (
        'A reading whose weakest character is at least this likely is marked confident. 0 gives '
        'no confident tier.'
    ),
    'text_vote_method': (
        'How the photos of one object agree on one reading: off (each photo keeps its own), '
        'best_frame, or aligned_vote. A reading a person typed is never out-voted.'
    ),
    'text_vote_basis': (
        'Which photos are frames of one object: near_dup (a near-duplicate group of the library) '
        'or capture_window (that group, cut where two photos were taken further apart than the window).'
    ),
    'item_text_enabled': (
        'Store every text line read on an item crop, so the items can be searched by the text '
        'on them. Needs a profile that reads text.'
    ),
    'item_text_min_confidence': 'Lines read below this recognition score are not stored.',
    'text_vote_window_s': 'Seconds between two photos of one object, for the capture_window basis.',
    'text_vote_min_frames': 'Photos with a reading a group needs before it votes.',
    'region_class_name': 'The class the region boxes are exported as.',
}


def _group(name: str) -> str:
    if name in _IDENTITY:
        return 'identity'
    if name in _ITEMS:
        return 'items'
    if name in _VERIFY:
        return 'verify'
    if name.startswith('gate_'):
        return 'gating'
    if name.startswith('segmenter_'):
        return 'segmenter'
    if name.startswith(('text_', 'ocr_', 'item_text_')) or name == 'plate_text':
        return 'text'
    if name.startswith(('detector_', 'human_detector_')) or name in (
        'input_size',
        'confidence_floor',
        'batch_limit',
        'region_nms_iou',
        'max_regions_per_item',
        'letterbox_fill',
        'secondary_shape_groups',
    ):
        return 'detector'
    return 'advanced'


def _applies_when(name: str) -> AppliesWhen | None:
    if name.startswith('text_hint_'):
        return 'text_hint'
    if (name.startswith(('text_', 'ocr_', 'item_text_')) and name != 'text_reader') or (
        name == 'plate_text'
    ):
        return 'reads_text'
    if name.startswith(('segmenter_', 'gate_')):
        return 'segmenter'
    if name.startswith('detector_') or name in ('input_size', 'confidence_floor', 'batch_limit'):
        return 'detector'
    return None


def _default(f: dataclasses.Field[Any]) -> Any:
    if f.default is not dataclasses.MISSING:
        value = f.default
    elif f.default_factory is not dataclasses.MISSING:
        value = f.default_factory()
    else:
        return None
    if isinstance(value, frozenset):
        return sorted(value)
    return list(value) if isinstance(value, tuple) else value


def build_region_profile_schema() -> RegionProfileSchema:
    rows: list[RegionProfileFieldSchema] = []
    for f in dataclasses.fields(DetectionProfile):
        if f.name == 'name' or f.name not in RegionProfileBody.model_fields:
            continue
        choices_from, empty_choice = _CHOICES.get(f.name, (None, None))
        low_high = PROFILE_FIELD_RANGES.get(f.name)
        rows.append(
            RegionProfileFieldSchema(
                field=f.name,
                label=f.name.replace('_', ' ').capitalize(),
                group=_group(f.name),
                type=_TYPES[str(f.type)],
                default=_default(f),
                min=low_high[0] if low_high else None,
                max=low_high[1] if low_high else None,
                advanced=f.name not in _CORE,
                applies_when=_applies_when(f.name),
                choices_from=choices_from,
                empty_choice=empty_choice,
                help=_HELP.get(f.name, ''),
            )
        )
    return RegionProfileSchema(fields=rows, groups=list(GROUPS))


__all__ = ['GROUPS', 'build_region_profile_schema']
