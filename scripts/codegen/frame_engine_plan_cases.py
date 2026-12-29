"""The plan texts of ``contracts/json/frame_engine_plan_cases.json`` (plan 17, section 3, "Contract").

Each case is the exact text a client may send as the ``plan`` input and whether the request carries
``boxes``. The outcome is never written here: the generator runs ``frame_engine_wire.parse_plan`` on
every case and records its answer (the plan it parsed to, or the fault), so the Python parser is the
definition and the native parser is held to it case by case.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable


DETECTOR = {'model': 'det', 'input_size': 640, 'letterbox_fill': 114}
#: A later detector (``more_detectors``): model, input size, fill. The region detector adds its floor.
EXTRA = {'model': 'det_b', 'input_size': 640, 'letterbox_fill': 114}
REGION = {
    'model': 'det_region',
    'input_size': 320,
    'letterbox_fill': 114,
    'confidence_floor': 0.3,
}
#: The key-point model of the branch ``pose``: its own letterbox of the whole photo.
POSE = {'model': 'pose_model', 'input_size': 640, 'letterbox_fill': 114}
#: The rotated-box model of the branch ``obb``: the same settings, at its own input size.
OBB = {'model': 'obb_model', 'input_size': 1024, 'letterbox_fill': 114}
EMBED = {'model': 'pe', 'size': 336}
CROP_EMBED = {'model': 'pe_crop', 'size': 224, 'batch': 32}
#: The classifier of the branch ``classify_crops``; every field is written.
CROP_CLASSIFY = {
    'model': 'cls_model',
    'size': 224,
    'batch': 32,
    'crop_recipe': 'center_crop_antialias',
    'top_k': 1,
}
FACES = {
    'detector': 'scrfd',
    'input_size': 640,
    'recogniser': 'arcface',
    'batch': 32,
    'score_min': 0.5,
    'nms': 0.4,
    'max_faces': 128,
}
OCR = {
    'detector': 'ocr_det',
    'recogniser': 'ocr_rec',
    'batch': 16,
    'max_lines': 128,
    'det_side': 960,
}
#: The ``expressions`` branch's models (plan 17 section 3.2).
EXPRESSIONS = {'landmarker': 'facemesh_v2', 'blendshapes': 'blendshape_v2'}
#: Two stored faces of a backfill: one with the detector's five points, one a person drew.
GIVEN_POINTS = [150, 180, 250, 180, 200, 230, 160, 280, 240, 280]
GIVEN: list[dict[str, Any]] = [
    {'box': [100, 120.5, 300, 330], 'landmarks': GIVEN_POINTS},
    {'box': [400, 100, 480, 190]},
]
LINE_READER = {
    'model': 'line_reader',
    'height': 64,
    'width': 128,
    'alphabet': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_',
    'pad_char': '_',
}


def _ocr_plan(ocr: dict[str, Any]) -> str:
    return _plan(branches=['ocr'], detector=None, embed=None, crops='none', ocr=ocr)


#: The ingest plan as the API builds it (``ingest_engine_plan``), written by hand with sorted keys.
INGEST_TEXT = (
    '{"branches": ["detect", "embed_frame", "embed_crops"], '
    '"crop_embed": {"batch": 32, "model": "pe_crop", "size": 224}, "crops": "inline", '
    '"detector": {"input_size": 640, "letterbox_fill": 114, "model": "det"}, '
    '"embed": {"model": "pe", "size": 336}, "version": 1}'
)


def _plan(**over: Any) -> str:
    """The ingest plan with ``over`` applied; a value of ``None`` removes the key. Each branch's
    settings object comes with its branch unless the case sets it."""
    body: dict[str, Any] = {
        'version': 1,
        'branches': ['detect', 'embed_frame', 'embed_crops'],
        'detector': DETECTOR,
        'crops': 'inline',
    }
    body.update(over)
    branches = body['branches'] or []
    if 'embed' not in over and 'embed_frame' in branches:
        body['embed'] = EMBED
    if 'crop_embed' not in over and 'embed_crops' in branches:
        body['crop_embed'] = CROP_EMBED
    return json.dumps({k: v for k, v in body.items() if v is not None})


def _edit(old: str, new: str) -> str:
    if old not in INGEST_TEXT:
        raise ValueError(f'{old!r} is not in the ingest text')
    return INGEST_TEXT.replace(old, new, 1)


def _valid() -> list[tuple[str, str, bool]]:
    lean = {'branches': ['detect', 'embed_frame'], 'crops': 'none'}
    boxes_only = {'branches': ['embed_frame', 'embed_crops'], 'detector': None, 'crops': 'none'}
    faces_only = {'branches': ['faces', 'face_embed'], 'detector': None, 'embed': None,
                  'crops': 'none', 'faces': FACES}  # fmt: skip
    region_only = _region(REGION)
    return [
        ('ingest_plan_as_the_api_sends_it', INGEST_TEXT, False),
        ('ingest_plan_built_here', _plan(), False),
        ('frame_plan', _plan(**lean), False),
        (
            'frame_plan_with_class_filter',
            _plan(branches=['detect', 'embed_crops'], embed=None, embed_classes=[2, 0, 5]),
            False,
        ),
        ('crops_inline_without_embedding', _plan(branches=['detect'], crops='inline'), False),
        (
            'signals_alone',
            _plan(branches=['signals'], detector=None, embed=None, crops='none'),
            False,
        ),
        (
            'signals_beside_detect',
            _plan(branches=['detect', 'signals'], embed=None, crops='none'),
            False,
        ),
        ('stored_boxes_embedded', _plan(**boxes_only), True),
        ('stored_boxes_crops_inline', _plan(branches=['embed_frame'], detector=None), True),
        (
            'defaults_are_filled_in',
            _plan(
                embed={'model': 'pe', 'size': 336},
                crop_embed={'model': 'c', 'size': 224, 'batch': 1},
            ),
            False,
        ),
        (
            'crop_recipe_and_fill_given',
            _plan(crop_embed={**CROP_EMBED, 'crop_recipe': 'letterbox', 'fill': 0}),
            False,
        ),
        ('frame_recipe_given', _plan(embed={**EMBED, 'frame_recipe': 'whole_frame'}), False),
        (
            'integers_where_floats_are_allowed',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'score_min': 1, 'nms': 0},
            ),
            False,
        ),
        (
            'branch_order_is_the_vocabulary_order',
            _plan(branches=['embed_crops', 'embed_frame', 'detect']),
            False,
        ),
        ('faces_with_embedding', _plan(**faces_only), False),
        (
            'faces_lean_defaults',
            _plan(branches=['faces'], detector=None, embed=None, crops='none', faces=FACES),
            False,
        ),
        (
            'faces_full',
            _plan(
                branches=['faces', 'face_embed'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'coarse': 256, 'tile_side': 1920, 'overlap': 160},
            ),
            False,
        ),
        (
            'faces_with_drawn_regions',
            _plan(
                branches=['faces', 'face_embed'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'regions': [[0.5, 0.25, 0.75, 0.75], [0, 0, 1, 1]]},
            ),
            False,
        ),
        (
            'ocr_lean',
            _plan(branches=['ocr'], detector=None, embed=None, crops='none', ocr=OCR),
            False,
        ),
        (
            'ocr_full',
            _plan(
                branches=['ocr'],
                detector=None,
                embed=None,
                crops='none',
                ocr={
                    **OCR,
                    'det_limit': 'min',
                    'det_max_side': 1920,
                    'det_antialias': True,
                    'thresh': 0.3,
                    'box_thresh': 0.5,
                    'unclip_ratio': 1.6,
                    'taps': 2,
                },
            ),
            False,
        ),
        ('ocr_line_reader', _ocr_plan({**OCR, 'line_reader': LINE_READER}), False),
        (
            'conditional_branch_after_detect',
            _plan(
                branches=['detect', 'ocr'],
                embed=None,
                crops='none',
                ocr=OCR,
                if_detected={'ocr': [2, 7]},
            ),
            False,
        ),
        (
            'renditions',
            _plan(
                branches=['detect'],
                crops='none',
                derivatives=[
                    {'name': 'thumb', 'side': 256},
                    {'name': 'preview', 'side': 1024, 'quality': 70, 'format': 'jpeg'},
                ],
            ),
            False,
        ),
        (
            'renditions_alone_with_faces',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces=FACES,
                derivatives=[{'name': 't', 'side': 16}],
            ),
            False,
        ),
        ('more_detectors_one', _plan(more_detectors=[EXTRA]), False),
        (
            'more_detectors_three_with_own_class_ids',
            _plan(
                more_detectors=[
                    {**EXTRA, 'embed_classes': [5, 1]},
                    {**EXTRA, 'model': 'det_c', 'input_size': 1280},
                    {**EXTRA, 'model': 'det_d', 'embed_classes': []},
                ],
            ),
            False,
        ),
        (
            'more_detectors_seven_is_eight_in_all',
            _plan(more_detectors=[{**EXTRA, 'model': f'det_{i}'} for i in range(7)]),
            False,
        ),
        (
            'more_detectors_null_class_ids_are_every_box',
            _plan(more_detectors=[{**EXTRA, 'embed_classes': None}]),
            False,
        ),
        (
            'more_detectors_with_lean_plan',
            _plan(branches=['detect'], crops='none', more_detectors=[EXTRA]),
            False,
        ),
        ('pose_alone', _plan(**_pose(POSE)), False),
        ('pose_alone_with_inline_crops', _plan(**{**_pose(POSE), 'crops': 'inline'}), False),
        (
            'pose_alone_with_embedded_crops',
            _plan(branches=['pose', 'embed_crops'], detector=None, embed=None, pose=POSE),
            False,
        ),
        ('pose_beside_detect', _plan(branches=['detect', 'pose'], crops='none', pose=POSE), False),
        (
            'pose_beside_detect_with_embedded_crops',
            _plan(branches=['detect', 'pose', 'embed_crops'], embed=None, pose=POSE),
            False,
        ),
        (
            'pose_with_its_own_suppression',
            _plan(**_pose({**POSE, 'suppression': {'conf': 0.5, 'max_det': 10}})),
            False,
        ),
        ('obb_alone', _plan(**_obb(OBB)), False),
        ('obb_alone_with_inline_crops', _plan(**{**_obb(OBB), 'crops': 'inline'}), False),
        (
            'obb_alone_with_embedded_crops',
            _plan(branches=['obb', 'embed_crops'], detector=None, embed=None, obb=OBB),
            False,
        ),
        ('obb_beside_detect', _plan(branches=['detect', 'obb'], crops='none', obb=OBB), False),
        (
            'obb_beside_detect_and_pose_with_embedded_crops',
            _plan(
                branches=['detect', 'pose', 'obb', 'embed_crops'], embed=None, pose=POSE, obb=OBB
            ),
            False,
        ),
        (
            'obb_with_its_own_suppression',
            _plan(**_obb({**OBB, 'suppression': {'conf': 0.5, 'max_det': 10}})),
            False,
        ),
        ('classify_after_obb_alone', _classify(CROP_CLASSIFY, 'obb'), False),
        ('classify_after_detect', _classify(), False),
        ('classify_after_pose_alone', _classify(CROP_CLASSIFY, 'pose'), False),
        ('classify_after_detect_and_pose', _classify(CROP_CLASSIFY, 'detect', 'pose'), False),
        (
            'classify_beside_the_crop_vectors',
            _classify(CROP_CLASSIFY, branches=['detect', 'embed_crops', 'classify_crops']),
            False,
        ),
        ('classify_alone_with_boxes', _given_classify(), True),
        ('classify_top_k_five', _classify({**CROP_CLASSIFY, 'top_k': 5}), False),
        (
            'classify_letterbox_recipe',
            _classify({**CROP_CLASSIFY, 'crop_recipe': 'letterbox'}),
            False,
        ),
        ('region_alone_with_boxes', _plan(**region_only), True),
        (
            'region_with_embedded_crops_and_frame',
            _plan(
                branches=['embed_frame', 'embed_crops', 'region'],
                detector=None,
                region_detector=REGION,
            ),
            True,
        ),
        (
            'region_detector_retired_raw_output',
            _plan(**{**region_only, 'region_detector': {**REGION, 'output': 'raw'}}),
            True,
        ),
        (
            'bytes_input_is_text_with_unicode_names',
            _plan(detector={**DETECTOR, 'model': 'détecteur'}),
            False,
        ),
    ]


def _more(settings: Any) -> dict[str, Any]:
    return {'more_detectors': settings}


def _pose(settings: Any) -> dict[str, Any]:
    return {'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': settings}


def _obb(settings: Any) -> dict[str, Any]:
    return {'branches': ['obb'], 'detector': None, 'crops': 'none', 'obb': settings}


def _classify(settings: Any = CROP_CLASSIFY, *boxes_of: str, **over: Any) -> str:
    """A classify plan over the boxes of ``boxes_of`` (the detector when none is named), ``over``
    applied to the plan."""
    branches = [*(boxes_of or ('detect',)), 'classify_crops']
    body: dict[str, Any] = {'branches': branches, 'crops': 'none', 'crop_classify': settings}
    if 'detect' not in branches:
        body['detector'] = None
    if 'pose' in branches:
        body['pose'] = POSE
    if 'obb' in branches:
        body['obb'] = OBB
    body.update(over)
    return _plan(**body)


def _given_classify() -> str:
    """The classifier alone over the request's stored boxes."""
    return _plan(
        branches=['classify_crops'], detector=None, crops='none', crop_classify=CROP_CLASSIFY
    )


def _region(settings: Any) -> dict[str, Any]:
    return {'branches': ['region'], 'detector': None, 'crops': 'none', 'region_detector': settings}


def _missing_field_cases(
    prefix: str, settings: dict[str, Any], make: Callable[[Any], dict[str, Any]], has_boxes: bool
) -> list[tuple[str, str, bool]]:
    """One case per required field of a detector settings object, with that field left out."""
    return [
        (
            f'{prefix}_{key}_missing',
            _plan(**make({k: v for k, v in settings.items() if k != key})),
            has_boxes,
        )
        for key in ('model', 'input_size', 'letterbox_fill', 'confidence_floor')
        if key in settings
    ]


def _faults() -> list[tuple[str, str, bool]]:
    d = DETECTOR
    return [
        ('not_json', '{', False),
        ('empty_text', '', False),
        ('not_an_object', '[]', False),
        ('null_plan', 'null', False),
        ('version_two', _plan(version=2), False),
        ('version_missing', _plan(version=None), False),
        ('version_string', _plan(version='1'), False),
        ('version_null', '{"version": null}', False),
        ('unknown_top_field', _plan(extra=1), False),
        ('branches_missing', _plan(branches=None), False),
        ('branches_not_a_list', _plan(branches='detect'), False),
        ('empty_plan', _plan(branches=[]), False),
        ('unknown_branch', _plan(branches=['detect', 'near_duplicates']), False),
        ('unknown_branch_non_string', _plan(branches=['detect', 3]), False),
        ('duplicate_branch', _plan(branches=['detect', 'detect']), False),
        ('crops_without_detect', _plan(branches=['embed_crops'], crops='none'), False),
        ('crops_inline_without_detect', _plan(branches=['embed_frame'], crops='inline'), False),
        ('face_embed_without_faces', _plan(branches=['face_embed']), False),
        ('detector_missing', _plan(detector=None), False),
        ('embed_missing', _plan(embed=None), False),
        ('crop_embed_missing', _plan(crop_embed=None), False),
        (
            'faces_missing',
            _plan(branches=['faces'], detector=None, embed=None, crops='none'),
            False,
        ),
        ('ocr_missing', _plan(branches=['ocr'], detector=None, embed=None, crops='none'), False),
        ('detector_size_zero', _plan(detector={**d, 'input_size': 0}), False),
        ('detector_fill_over_255', _plan(detector={**d, 'letterbox_fill': 256}), False),
        ('detector_unknown_field', _plan(detector={**d, 'nms': 1}), False),
        ('detector_not_an_object', _plan(detector='det'), False),
        ('embed_unknown_field', _plan(embed={**EMBED, 'batch': 32}), False),
        (
            'embed_crop_recipe_not_allowed',
            _plan(embed={**EMBED, 'crop_recipe': 'letterbox'}),
            False,
        ),
        ('embed_frame_recipe_unknown', _plan(embed={**EMBED, 'frame_recipe': 'centre'}), False),
        ('crop_batch_is_a_bool', _plan(crop_embed={**CROP_EMBED, 'batch': True}), False),
        ('crop_batch_is_a_float', _plan(crop_embed={**CROP_EMBED, 'batch': 32.0}), False),
        ('crop_size_below_range', _plan(crop_embed={**CROP_EMBED, 'size': 8}), False),
        ('crop_fill_over_255', _plan(crop_embed={**CROP_EMBED, 'fill': 256}), False),
        (
            'crop_recipe_resize_crop',
            _plan(crop_embed={**CROP_EMBED, 'crop_recipe': 'resize_crop'}),
            False,
        ),
        (
            'crop_recipe_centre_crop',
            _plan(crop_embed={**CROP_EMBED, 'crop_recipe': 'centre_crop'}),
            False,
        ),
        ('crop_embed_unknown_field', _plan(crop_embed={**CROP_EMBED, 'extra': 1}), False),
        (
            'crop_embed_without_its_branch',
            _plan(branches=['detect', 'embed_frame'], crop_embed=CROP_EMBED, crops='none'),
            False,
        ),
        ('embed_without_its_branch', _plan(branches=['detect', 'embed_crops'], embed=EMBED), False),
        ('crops_value_unknown', _plan(crops='thumb'), False),
        ('crops_value_empty', _plan(crops=''), False),
        ('embed_classes_not_a_list', _plan(embed_classes=['car']), False),
        ('embed_classes_not_integers', _plan(embed_classes=[1.5]), False),
        ('embed_classes_negative', _plan(embed_classes=[-1]), False),
        (
            'embed_classes_without_crops',
            _plan(branches=['detect', 'embed_frame'], embed_classes=[2]),
            False,
        ),
        (
            'embed_classes_with_stored_boxes',
            _plan(
                branches=['embed_frame', 'embed_crops'],
                detector=None,
                crops='none',
                embed_classes=[1],
            ),
            True,
        ),
        ('if_detected_not_an_object', _plan(if_detected=[1]), False),
        ('condition_on_embed_crops', _plan(if_detected={'embed_crops': [2]}), False),
        ('condition_on_ocr_not_in_plan', _plan(if_detected={'ocr': [2]}), False),
        (
            'condition_without_detect',
            _plan(
                branches=['ocr'],
                detector=None,
                embed=None,
                crops='none',
                ocr=OCR,
                if_detected={'ocr': [2]},
            ),
            False,
        ),
        ('derivatives_not_a_list', _plan(derivatives={'thumb': 256}), False),
        ('rendition_side_out_of_range', _plan(derivatives=[{'name': 't', 'side': 8}]), False),
        (
            'rendition_format_unknown',
            _plan(derivatives=[{'name': 't', 'side': 64, 'format': 'png'}]),
            False,
        ),
        (
            'faces_input_not_a_multiple_of_32',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'input_size': 650},
            ),
            False,
        ),
        (
            'faces_score_out_of_range',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'score_min': 1.5},
            ),
            False,
        ),
        (
            'faces_region_short',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'regions': [[0.1, 0.1, 0.2]]},
            ),
            False,
        ),
        (
            'faces_region_inverted',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'regions': [[0.2, 0.1, 0.1, 0.3]]},
            ),
            False,
        ),
        (
            'faces_region_out_of_range',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'regions': [[0.1, 0.1, 1.2, 0.3]]},
            ),
            False,
        ),
        (
            'faces_regions_too_many',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={
                    **FACES,
                    'regions': [
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                        [0.1, 0.1, 0.2, 0.3],
                    ],
                },
            ),
            False,
        ),
        (
            'faces_regions_not_a_list',
            _plan(
                branches=['faces'],
                detector=None,
                embed=None,
                crops='none',
                faces={**FACES, 'regions': 'all'},
            ),
            False,
        ),
        (
            'faces_unknown_field',
            _plan(
                branches=['faces'], detector=None, embed=None, crops='none', faces={**FACES, 'x': 1}
            ),
            False,
        ),
        (
            'ocr_batch_over_profile',
            _plan(
                branches=['ocr'], detector=None, embed=None, crops='none', ocr={**OCR, 'batch': 17}
            ),
            False,
        ),
        (
            'ocr_limit_unknown',
            _plan(
                branches=['ocr'],
                detector=None,
                embed=None,
                crops='none',
                ocr={**OCR, 'det_limit': 'mid'},
            ),
            False,
        ),
        (
            'ocr_antialias_not_a_bool',
            _plan(
                branches=['ocr'],
                detector=None,
                embed=None,
                crops='none',
                ocr={**OCR, 'det_antialias': 1},
            ),
            False,
        ),
        ('ocr_line_reader_not_an_object', _ocr_plan({**OCR, 'line_reader': 'line_reader'}), False),
        (
            'ocr_line_reader_unknown_field',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'colour': 'rgb'}}),
            False,
        ),
        *(
            (
                f'ocr_line_reader_{key}_missing',
                _ocr_plan(
                    {**OCR, 'line_reader': {k: v for k, v in LINE_READER.items() if k != key}}
                ),
                False,
            )
            for key in LINE_READER
        ),
        (
            'ocr_line_reader_pad_not_in_alphabet',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'pad_char': '-'}}),
            False,
        ),
        (
            'ocr_line_reader_pad_is_two_characters',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'pad_char': '__'}}),
            False,
        ),
        (
            'ocr_line_reader_alphabet_repeats_a_character',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'alphabet': 'AAB_'}}),
            False,
        ),
        (
            'ocr_line_reader_alphabet_too_short',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'alphabet': '_', 'pad_char': '_'}}),
            False,
        ),
        (
            'ocr_line_reader_width_over_range',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'width': 513}}),
            False,
        ),
        (
            'ocr_line_reader_height_under_range',
            _ocr_plan({**OCR, 'line_reader': {**LINE_READER, 'height': 7}}),
            False,
        ),
        ('more_detectors_not_a_list', _plan(more_detectors=EXTRA), False),
        ('more_detectors_empty', _plan(more_detectors=[]), False),
        (
            'more_detectors_eight_is_nine_in_all',
            _plan(more_detectors=[{**EXTRA, 'model': f'det_{i}'} for i in range(8)]),
            False,
        ),
        (
            'more_detectors_too_many_before_each_entry_is_read',
            _plan(more_detectors=[{} for _ in range(8)]),
            False,
        ),
        ('more_detectors_entry_not_an_object', _plan(more_detectors=['det_b']), False),
        ('more_detectors_unknown_field', _plan(more_detectors=[{**EXTRA, 'nms': 0.5}]), False),
        *_missing_field_cases('more_detectors', EXTRA, lambda entry: _more([entry]), False),
        (
            'more_detectors_size_below_range',
            _plan(more_detectors=[{**EXTRA, 'input_size': 16}]),
            False,
        ),
        (
            'more_detectors_fill_over_255',
            _plan(more_detectors=[{**EXTRA, 'letterbox_fill': 256}]),
            False,
        ),
        (
            'more_detectors_retired_floor_field',
            _plan(more_detectors=[{**EXTRA, 'confidence_floor': 0.25}]),
            False,
        ),
        (
            'more_detectors_retired_raw_output',
            _plan(more_detectors=[{**EXTRA, 'output': 'raw'}]),
            False,
        ),
        (
            'more_detectors_retired_fused_output',
            _plan(more_detectors=[{**EXTRA, 'output': 'fused'}]),
            False,
        ),
        (
            'more_detectors_classes_not_integers',
            _plan(more_detectors=[{**EXTRA, 'embed_classes': ['car']}]),
            False,
        ),
        (
            'more_detectors_second_entry_is_named',
            _plan(more_detectors=[EXTRA, {**EXTRA, 'model': 'det_c', 'output': 'raw'}]),
            False,
        ),
        (
            'more_detectors_model_of_the_main_one',
            _plan(more_detectors=[{**EXTRA, 'model': 'det'}]),
            False,
        ),
        (
            'more_detectors_model_twice',
            _plan(more_detectors=[EXTRA, {**EXTRA, 'input_size': 320}]),
            False,
        ),
        (
            'more_detectors_without_detect',
            _plan(branches=['embed_frame'], detector=None, crops='none', more_detectors=[EXTRA]),
            False,
        ),
        (
            'more_detectors_classes_without_crop_vectors',
            _plan(
                branches=['detect', 'embed_frame'],
                crops='none',
                more_detectors=[{**EXTRA, 'embed_classes': [1]}],
            ),
            False,
        ),
        (
            'region_without_boxes',
            _plan(branches=['region'], detector=None, crops='none', region_detector=REGION),
            False,
        ),
        (
            'region_beside_detect_with_boxes',
            _plan(branches=['detect', 'region'], crops='none', region_detector=REGION),
            True,
        ),
        (
            'region_beside_detect_without_boxes',
            _plan(branches=['detect', 'region'], crops='none', region_detector=REGION),
            False,
        ),
        (
            'region_without_its_settings',
            _plan(branches=['region'], detector=None, crops='none'),
            True,
        ),
        (
            'region_settings_without_the_branch',
            _plan(branches=['embed_frame'], detector=None, crops='none', region_detector=REGION),
            False,
        ),
        *_missing_field_cases('region_detector', REGION, _region, True),
        (
            'region_detector_unknown_field',
            _plan(**_region({**REGION, 'embed_classes': [1]})),
            True,
        ),
        ('region_detector_not_an_object', _plan(**_region('det')), True),
        ('region_detector_retired_output', _plan(**_region({**REGION, 'output': 'fused'})), True),
        ('region_detector_size_over_range', _plan(**_region({**REGION, 'input_size': 4097})), True),
        (
            'region_detector_floor_below_zero',
            _plan(**_region({**REGION, 'confidence_floor': -0.1})),
            True,
        ),
        ('boxes_with_detect', _plan(), True),
        ('boxes_with_pose', _plan(**_pose(POSE)), True),
        (
            'boxes_with_pose_and_crops',
            _plan(branches=['embed_frame', 'embed_crops', 'pose'], detector=None, pose=POSE),
            True,
        ),
        (
            'pose_without_its_settings',
            _plan(branches=['pose'], detector=None, crops='none'),
            False,
        ),
        (
            'pose_settings_without_the_branch',
            _plan(branches=['embed_frame'], detector=None, crops='none', pose=POSE),
            False,
        ),
        *_missing_field_cases('pose', POSE, _pose, False),
        ('pose_unknown_field', _plan(**_pose({**POSE, 'confidence_floor': 0.2})), False),
        ('pose_retired_output', _plan(**_pose({**POSE, 'output': 'raw'})), False),
        ('pose_not_an_object', _plan(**_pose('pose_model')), False),
        ('pose_size_over_range', _plan(**_pose({**POSE, 'input_size': 4097})), False),
        ('pose_fill_over_range', _plan(**_pose({**POSE, 'letterbox_fill': 256})), False),
        (
            'pose_crop_classes_without_a_detector',
            _plan(
                branches=['pose', 'embed_crops'],
                detector=None,
                embed=None,
                pose=POSE,
                embed_classes=[0],
            ),
            False,
        ),
        (
            'pose_condition_without_a_detector',
            _plan(**{**_pose(POSE), 'crops': 'inline', 'if_detected': {'ocr': [0]}}),
            False,
        ),
        ('boxes_with_obb', _plan(**_obb(OBB)), True),
        (
            'boxes_with_obb_and_crops',
            _plan(branches=['embed_frame', 'embed_crops', 'obb'], detector=None, obb=OBB),
            True,
        ),
        ('obb_without_its_settings', _plan(branches=['obb'], detector=None, crops='none'), False),
        (
            'obb_settings_without_the_branch',
            _plan(branches=['embed_frame'], detector=None, crops='none', obb=OBB),
            False,
        ),
        *_missing_field_cases('obb', OBB, _obb, False),
        ('obb_unknown_field', _plan(**_obb({**OBB, 'angle': 0})), False),
        ('obb_not_an_object', _plan(**_obb('obb_model')), False),
        ('obb_model_empty', _plan(**_obb({**OBB, 'model': ''})), False),
        ('obb_size_over_range', _plan(**_obb({**OBB, 'input_size': 4097})), False),
        ('obb_fill_over_range', _plan(**_obb({**OBB, 'letterbox_fill': 256})), False),
        ('classify_without_boxes', _given_classify(), False),
        ('classify_without_its_settings', _classify(None), False),
        (
            'classify_settings_without_the_branch',
            _plan(branches=['detect'], crops='none', crop_classify=CROP_CLASSIFY),
            False,
        ),
        *(
            (
                f'classify_{key}_missing',
                _classify({k: v for k, v in CROP_CLASSIFY.items() if k != key}),
                False,
            )
            for key in CROP_CLASSIFY
        ),
        ('classify_unknown_field', _classify({**CROP_CLASSIFY, 'fill': 0}), False),
        ('classify_not_an_object', _classify('cls_model'), False),
        ('classify_model_empty', _classify({**CROP_CLASSIFY, 'model': ''}), False),
        (
            'classify_recipe_unknown',
            _classify({**CROP_CLASSIFY, 'crop_recipe': 'centre_crop'}),
            False,
        ),
        ('classify_top_k_a_bool', _classify({**CROP_CLASSIFY, 'top_k': True}), False),
        ('classify_batch_a_float', _classify({**CROP_CLASSIFY, 'batch': 2.0}), False),
        ('boxes_unused', _plan(branches=['embed_frame'], detector=None, crops='none'), True),
        (
            'detect_missing_for_crops_with_no_boxes',
            _plan(branches=['embed_frame', 'embed_crops'], detector=None, crops='none'),
            False,
        ),
    ]


def _set(text: str, path: tuple[str | int, ...], value: Any) -> str:
    """``text`` with the JSON value at ``path`` replaced."""
    body = json.loads(text)
    node = body
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return json.dumps(body)


def _boundaries() -> list[tuple[str, str, bool]]:
    """Each numeric plan field at, just below and just above both ends of its range, so the native
    parser's ranges are held to the Python ones without a table of its own to trust: the generator
    writes only the inputs, the recorded answers are ``parse_plan``'s."""
    ingest = _plan()
    faces = _plan(branches=['faces'], detector=None, embed=None, crops='none', faces=FACES)
    ocr = _plan(branches=['ocr'], detector=None, embed=None, crops='none', ocr=OCR)
    renditions = _plan(derivatives=[{'name': 't', 'side': 64, 'quality': 85}])
    classes = _plan(embed_classes=[0])
    extra = _plan(more_detectors=[{**EXTRA, 'embed_classes': [0]}])
    region = _plan(branches=['region'], detector=None, crops='none', region_detector=REGION)
    pose = _plan(**_pose(POSE))
    obb = _plan(**_obb(OBB))
    classify = _classify()
    conditional = _plan(
        branches=['detect', 'ocr'], embed=None, crops='none', ocr=OCR, if_detected={'ocr': [2]}
    )
    ints: list[tuple[str, str, tuple[str | int, ...], int, int]] = [
        ('detector_input_size', ingest, ('detector', 'input_size'), 32, 4096),
        ('detector_fill', ingest, ('detector', 'letterbox_fill'), 0, 255),
        ('embed_size', ingest, ('embed', 'size'), 16, 4096),
        ('crop_size', ingest, ('crop_embed', 'size'), 16, 4096),
        ('crop_batch', ingest, ('crop_embed', 'batch'), 1, 1024),
        ('crop_fill', ingest, ('crop_embed', 'fill'), 0, 255),
        ('faces_input_size', faces, ('faces', 'input_size'), 32, 4096),
        ('faces_batch', faces, ('faces', 'batch'), 1, 1024),
        ('faces_max', faces, ('faces', 'max_faces'), 1, 100_000),
        ('faces_coarse', faces, ('faces', 'coarse'), 0, 640),
        ('faces_tile', faces, ('faces', 'tile_side'), 0, 65_535),
        ('faces_overlap', faces, ('faces', 'overlap'), 0, 639),
        ('ocr_batch', ocr, ('ocr', 'batch'), 1, 16),
        ('ocr_lines', ocr, ('ocr', 'max_lines'), 1, 10_000),
        ('ocr_side', ocr, ('ocr', 'det_side'), 32, 4096),
        ('ocr_max_side', ocr, ('ocr', 'det_max_side'), 32, 1920),
        ('ocr_taps', ocr, ('ocr', 'taps'), 1, 8),
        ('rendition_side', renditions, ('derivatives', 0, 'side'), 16, 4096),
        ('rendition_quality', renditions, ('derivatives', 0, 'quality'), 1, 100),
        ('embed_class_id', classes, ('embed_classes', 0), 0, 1_000_000),
        ('if_detected_id', conditional, ('if_detected', 'ocr', 0), 0, 1_000_000),
        ('more_input_size', extra, ('more_detectors', 0, 'input_size'), 32, 4096),
        ('more_fill', extra, ('more_detectors', 0, 'letterbox_fill'), 0, 255),
        ('more_class_id', extra, ('more_detectors', 0, 'embed_classes', 0), 0, 1_000_000),
        ('region_input_size', region, ('region_detector', 'input_size'), 32, 4096),
        ('region_fill', region, ('region_detector', 'letterbox_fill'), 0, 255),
        ('pose_input_size', pose, ('pose', 'input_size'), 32, 4096),
        ('pose_fill', pose, ('pose', 'letterbox_fill'), 0, 255),
        ('obb_input_size', obb, ('obb', 'input_size'), 32, 4096),
        ('obb_fill', obb, ('obb', 'letterbox_fill'), 0, 255),
        ('classify_size', classify, ('crop_classify', 'size'), 16, 4096),
        ('classify_batch', classify, ('crop_classify', 'batch'), 1, 1024),
        ('classify_top_k', classify, ('crop_classify', 'top_k'), 1, 5),
    ]
    floats: list[tuple[str, str, tuple[str | int, ...], float, float]] = [
        ('faces_score_min', faces, ('faces', 'score_min'), 0.0, 1.0),
        ('faces_nms', faces, ('faces', 'nms'), 0.0, 1.0),
        ('ocr_thresh', ocr, ('ocr', 'thresh'), 0.0, 1.0),
        ('ocr_box_thresh', ocr, ('ocr', 'box_thresh'), 0.0, 1.0),
        ('ocr_unclip', ocr, ('ocr', 'unclip_ratio'), 0.0, 10.0),
        ('region_floor', region, ('region_detector', 'confidence_floor'), 0.0, 1.0),
    ]
    cases: list[tuple[str, str, bool]] = []
    for name, base, path, lo, hi in ints:
        for label, value in (('lo', lo), ('below', lo - 1), ('hi', hi), ('above', hi + 1)):
            cases.append((f'range_{name}_{label}', _set(base, path, value), False))
    for fname, fbase, fpath, lo_f, hi_f in floats:
        for label, fvalue in (
            ('lo', lo_f),
            ('below', lo_f - 0.5),
            ('hi', hi_f),
            ('above', hi_f + 0.5),
        ):
            cases.append((f'range_{fname}_{label}', _set(fbase, fpath, fvalue), False))
    # an integer where a float is allowed, and the huge and the exponent spellings
    cases.append(('range_faces_score_min_integer', _set(faces, ('faces', 'score_min'), 1), False))
    cases.append(('range_big_integer', _set(ingest, ('detector', 'input_size'), 10**30), False))
    cases.append(('range_big_version', _set(ingest, ('version',), 10**30), False))
    cases.append(('range_float_version_text', _edit('"version": 1', '"version": 1.50'), False))
    return cases


def _quirks() -> list[tuple[str, str, bool]]:
    """The four ways Python's ``json`` and ``==`` accept what another parser would not (plan 17,
    review finding m4). The API never sends one."""
    cases: list[tuple[str, str, bool]] = [
        ('quirk_version_true', _edit('"version": 1', '"version": true'), False),
        ('quirk_version_one_point_zero', _edit('"version": 1', '"version": 1.0'), False),
        ('quirk_version_exponent', _edit('"version": 1', '"version": 1e0'), False),
        ('quirk_version_false', _edit('"version": 1', '"version": false'), False),
    ]
    for label, literal in (
        ('nan', 'NaN'),
        ('infinity', 'Infinity'),
        ('minus_infinity', '-Infinity'),
    ):
        cases.append(
            (f'quirk_{label}_version', _edit('"version": 1', f'"version": {literal}'), False)
        )
        cases.append((f'quirk_{label}_size', _edit('"size": 336', f'"size": {literal}'), False))
        cases.append(
            (
                f'quirk_{label}_fill',
                _edit('"letterbox_fill": 114', f'"letterbox_fill": {literal}'),
                False,
            )
        )
    cases += [
        ('quirk_duplicate_version', _edit('"version": 1', '"version": 1, "version": 1'), False),
        (
            'quirk_duplicate_crops_differing',
            _edit('"crops": "inline"', '"crops": "none", "crops": "inline"'),
            False,
        ),
        ('quirk_duplicate_nested', _edit('"size": 336', '"size": 336, "size": 224'), False),
        (
            'quirk_duplicate_in_detector',
            _edit('"model": "det"', '"model": "det", "model": "x"'),
            False,
        ),
        ('same_key_in_different_objects_is_fine', INGEST_TEXT, False),
    ]
    return cases


def _derived_work() -> list[tuple[str, str, bool, bool]]:
    """A plan with no branch is valid only when the request's ``derived`` asks for cuts or
    renditions (``derived_work``) or the plan itself names ``derivatives`` (the upload leg of the
    open-vocabulary test: one downscale, no model); the other plan rules still hold for it. Each case is
    ``(id, plan text, has_boxes, derived_work)``."""
    bare = json.dumps({'version': 1, 'branches': []})
    with_branch = {'version': 1, 'branches': ['detect'], 'detector': DETECTOR}
    return [
        ('no_branch_with_derived_work', bare, False, True),
        ('no_branch_without_derived_work', bare, False, False),
        ('no_branch_with_derived_work_and_boxes', bare, True, True),
        ('no_branch_without_derived_work_and_boxes', bare, True, False),
        ('no_branch_crops_inline_with_derived_work', _plan(branches=[], detector=None), False, True),
        ('no_branch_embed_settings_with_derived_work', _plan(branches=[], detector=None, crops='none', embed=EMBED), False, True),
        ('no_branch_faces_settings_with_derived_work', _plan(branches=[], detector=None, crops='none', faces=FACES), False, True),
        ('no_branch_ocr_settings_with_derived_work', _plan(branches=[], detector=None, crops='none', ocr=OCR), False, True),
        ('no_branch_condition_with_derived_work', _plan(branches=[], detector=None, crops='none', if_detected={'faces': [1]}), False, True),
        ('no_branch_wrong_type_with_derived_work', '{"version": 1, "branches": "none"}', False, True),
        ('no_branch_wrong_version_with_derived_work', '{"version": 2, "branches": []}', False, True),
        ('no_branch_unknown_field_with_derived_work', '{"version": 1, "branches": [], "extra": 1}', False, True),
        ('no_branch_detector_settings_with_derived_work', _plan(branches=[], crops='none'), False, True),
        (
            'no_branch_renditions_with_derived_work',
            _plan(branches=[], detector=None, crops='none', derivatives=[{'name': 't', 'side': 64}]),
            False,
            True,
        ),
        (
            'no_branch_more_detectors_with_derived_work',
            _plan(branches=[], detector=None, crops='none', more_detectors=[EXTRA]),
            False,
            True,
        ),
        (
            'no_branch_region_settings_with_derived_work',
            _plan(branches=[], detector=None, crops='none', region_detector=REGION),
            False,
            True,
        ),
        (
            'no_branch_with_plan_renditions',
            _plan(branches=[], detector=None, crops='none', derivatives=[{'name': 't', 'side': 64}]),
            False,
            False,
        ),
        (
            'no_branch_with_plan_renditions_and_boxes',
            _plan(branches=[], detector=None, crops='none', derivatives=[{'name': 't', 'side': 64}]),
            True,
            False,
        ),
        (
            'no_branch_with_plan_renditions_and_detector_settings',
            _plan(branches=[], crops='none', derivatives=[{'name': 't', 'side': 64}]),
            False,
            False,
        ),
        (
            'no_branch_with_empty_plan_renditions',
            _plan(branches=[], detector=None, crops='none', derivatives=[]),
            False,
            False,
        ),
        ('a_plan_with_a_branch_ignores_derived_work', json.dumps(with_branch), False, True),
        ('unknown_branch_with_derived_work', '{"version": 1, "branches": ["nope"]}', False, True),
    ]  # fmt: skip


def plan_cases() -> list[tuple[str, str, bool, bool]]:
    """``(id, plan text, has_boxes, derived_work)`` for every case, in a fixed order; ids are unique."""
    cases = [
        *((case_id, text, has_boxes, False) for case_id, text, has_boxes in _plain_cases()),
        *_derived_work(),
    ]
    ids = [c[0] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate case id')
    return cases


def _suppression_plan(site: str, value: Any) -> tuple[str, bool]:
    """A plan whose detector at ``site`` carries ``suppression`` ``value``, and whether it has boxes."""
    if site == 'detector':
        return _plan(detector={**DETECTOR, 'suppression': value}), False
    if site == 'more_detectors':
        return _plan(more_detectors=[{**EXTRA, 'suppression': value}]), False
    if site == 'pose':
        return _plan(**_pose({**POSE, 'suppression': value})), False
    if site == 'obb':
        return _plan(**_obb({**OBB, 'suppression': value})), False
    return _plan(**_region({**REGION, 'suppression': value})), True


#: Values of ``suppression`` the plan accepts, and values it refuses (the bounds of
#: ``src/domain/suppression.py``: 0 to 1 for the floor and the threshold, 1 to 300 rows).
_SUPPRESSION_VALID: dict[str, Any] = {
    'full': {'conf': 0.4, 'iou': 0.5, 'agnostic': False, 'max_det': 100},
    'empty': {},
    'conf_only': {'conf': 0.9},
    'integers_for_the_fractions': {'conf': 0, 'iou': 1},
    'bounds': {'conf': 1.0, 'iou': 0.0, 'max_det': 300},
    'one_row': {'max_det': 1},
}
_SUPPRESSION_REFUSED: dict[str, Any] = {
    'conf_above_one': {'conf': 1.5},
    'conf_below_zero': {'conf': -0.1},
    'conf_a_bool': {'conf': True},
    'conf_a_string': {'conf': '0.5'},
    'conf_null': {'conf': None},
    'iou_above_one': {'iou': 1.01},
    'iou_below_zero': {'iou': -1},
    'agnostic_an_integer': {'agnostic': 1},
    'agnostic_a_string': {'agnostic': 'yes'},
    'agnostic_null': {'agnostic': None},
    'max_det_zero': {'max_det': 0},
    'max_det_over_the_rows': {'max_det': 301},
    'max_det_a_float': {'max_det': 1.5},
    'max_det_a_bool': {'max_det': True},
    'max_det_a_string': {'max_det': '5'},
    'unknown_field': {'nms': 0.5},
    'not_an_object': [0.5],
    'null': None,
}


def _suppression_cases() -> list[tuple[str, str, bool]]:
    cases: list[tuple[str, str, bool]] = []
    for site in ('detector', 'more_detectors', 'region_detector', 'pose', 'obb'):
        for name, value in _SUPPRESSION_VALID.items():
            text, has_boxes = _suppression_plan(site, value)
            cases.append((f'suppression_{site}_{name}', text, has_boxes))
        for name, value in _SUPPRESSION_REFUSED.items():
            text, has_boxes = _suppression_plan(site, value)
            cases.append((f'suppression_{site}_refused_{name}', text, has_boxes))
    return cases


def _expressions(**over: Any) -> str:
    """Faces then expressions (or, with ``given``, expressions alone), ``over`` applied to the
    ``expressions`` object; a value of ``None`` removes the key."""
    body = {k: v for k, v in {**EXPRESSIONS, **over}.items() if v is not None}
    if 'given' in body:
        return _plan(branches=['expressions'], detector=None, crops='none', expressions=body)
    return _plan(
        branches=['faces', 'expressions'],
        detector=None,
        crops='none',
        faces=FACES,
        expressions=body,
    )


def _expression_cases() -> list[tuple[str, str, bool]]:
    given = GIVEN[0]
    points = GIVEN_POINTS
    return [
        ('expressions_with_faces', _expressions(), False),
        ('expressions_full', _expressions(batch=8, min_side_px=96), False),
        ('expressions_judge_every_size', _expressions(min_side_px=0), False),
        ('expressions_given', _expressions(given=GIVEN), False),
        ('expressions_given_empty', _expressions(given=[]), False),
        ('expressions_without_faces',
         _plan(branches=['expressions'], detector=None, crops='none', expressions=EXPRESSIONS),
         False),
        ('expressions_settings_missing',
         _plan(branches=['faces', 'expressions'], detector=None, crops='none', faces=FACES), False),
        ('expressions_settings_without_branch',
         _plan(branches=['faces'], detector=None, crops='none', faces=FACES,
               expressions=EXPRESSIONS), False),
        ('expressions_given_with_faces',
         _plan(branches=['faces', 'expressions'], detector=None, crops='none', faces=FACES,
               expressions={**EXPRESSIONS, 'given': GIVEN}), False),
        ('expressions_unknown_field', _expressions(mesh=True), False),
        ('expressions_landmarker_missing', _expressions(landmarker=None), False),
        ('expressions_blendshapes_empty', _expressions(blendshapes=''), False),
        ('expressions_batch_zero', _expressions(batch=0), False),
        ('expressions_batch_a_float', _expressions(batch=2.0), False),
        ('expressions_min_side_negative', _expressions(min_side_px=-1), False),
        ('expressions_given_not_a_list', _expressions(given=given), False),
        ('expressions_given_box_inverted', _expressions(given=[{'box': [300, 120, 100, 330]}]), False),
        ('expressions_given_box_short', _expressions(given=[{'box': [100, 120, 300]}]), False),
        ('expressions_given_box_negative', _expressions(given=[{'box': [-1, 120, 300, 330]}]), False),
        ('expressions_given_box_missing', _expressions(given=[{'landmarks': points}]),
         False),
        ('expressions_given_landmarks_short',
         _expressions(given=[{**given, 'landmarks': points[:8]}]), False),
        ('expressions_given_landmarks_null', _expressions(given=[{**given, 'landmarks': None}]),
         False),
        ('expressions_given_landmark_a_bool',
         _expressions(given=[{**given, 'landmarks': [True, *points[1:]]}]), False),
        ('expressions_given_unknown_key', _expressions(given=[{**given, 'score': 0.9}]), False),
        ('expressions_given_too_many', _expressions(given=[GIVEN[1]] * 513), False),
    ]  # fmt: skip


def _plain_cases() -> list[tuple[str, str, bool]]:
    return [
        *_valid(),
        *_faults(),
        *_boundaries(),
        *_quirks(),
        *_suppression_cases(),
        *_expression_cases(),
    ]
