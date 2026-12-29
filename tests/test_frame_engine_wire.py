"""Frame engine protocol version 1: the plan is taken exactly as written or refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.processing_plan import BRANCHES


DETECTOR = {'model': 'yolov11_small_trt_end2end', 'input_size': 640, 'letterbox_fill': 114}
EMBED = {'model': 'pe_image_encoder', 'size': 336}
CROP_EMBED = {'model': 'pe_crop_encoder', 'size': 224, 'batch': 32}
FACES = {'detector': 'scrfd_u8', 'input_size': 640, 'recogniser': 'arcface_u8', 'batch': 32,
         'score_min': 0.5, 'nms': 0.4, 'max_faces': 128, 'coarse': 256, 'tile_side': 1920,
         'overlap': 160}  # fmt: skip
OCR = {
    'detector': 'paddleocr_det_trt_uint8',
    'recogniser': 'paddleocr_rec_trt_uint8',
    'batch': 16,
    'max_lines': 128,
    'det_side': 960,
}


def _plan(**over: Any) -> str:
    """The ingest plan; each encoder object comes with its branch unless the test sets it."""
    body: dict[str, Any] = {
        'version': 1,
        'branches': ['detect', 'embed_frame', 'embed_crops'],
        'detector': DETECTOR,
        'crops': 'inline',
    }
    body.update(over)
    if 'embed' not in over and 'embed_frame' in body['branches']:
        body['embed'] = EMBED
    if 'crop_embed' not in over and 'embed_crops' in body['branches']:
        body['crop_embed'] = CROP_EMBED
    return json.dumps({k: v for k, v in body.items() if v is not None})


def test_the_ingest_plan_parses_and_round_trips() -> None:
    plan = wire.parse_plan(_plan(), has_boxes=False)
    assert plan.branches == ('detect', 'embed_frame', 'embed_crops')
    assert plan.detector == wire.DetectorSpec('yolov11_small_trt_end2end', 640, 114)
    assert plan.embed == wire.EmbedSpec('pe_image_encoder', 336, 'whole_frame')
    assert plan.crop_embed == wire.CropEmbedSpec('pe_crop_encoder', 224, 32, 'letterbox', 128)
    assert plan.crops == 'inline'
    assert plan.embed_classes is None
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_the_engine_branches_are_the_plan_vocabulary() -> None:
    assert wire.ENGINE_BRANCHES == BRANCHES
    assert set(wire.ENGINE_BRANCHES) >= wire.BUILT_BRANCHES - {wire.DERIVATIVES}
    assert {'signals'} <= set(wire.ENGINE_BRANCHES)


def test_a_signals_plan_answers_the_sums_the_colours_and_the_sharpness_grid() -> None:
    plan = wire.parse_plan(
        _plan(branches=['signals'], detector=None, embed=None, crops='none'), has_boxes=False
    )
    assert plan.branches == ('signals',)
    assert wire.expected_outputs(plan) == (
        engine_out.QUALITY_SUMS,
        engine_out.COLOUR_COUNTS,
        engine_out.SHARPNESS_GRID,
    )
    assert engine_out.QUALITY_SUMS == 'quality_sums'
    assert engine_out.COLOUR_COUNTS == 'colour_counts'
    assert engine_out.SHARPNESS_GRID == 'sharpness_grid'
    assert engine_out.OUTPUT_DATATYPES[engine_out.QUALITY_SUMS] == 'INT64'
    assert engine_out.OUTPUT_DATATYPES[engine_out.COLOUR_COUNTS] == 'INT64'
    assert engine_out.OUTPUT_DATATYPES[engine_out.SHARPNESS_GRID] == 'INT64'
    assert 'signals' in wire.BUILT_BRANCHES


@pytest.mark.parametrize(
    ('text', 'fault'),
    [
        ('{', 'bad_json'),
        ('[]', 'bad_field'),
        (_plan(version=2), 'bad_version'),
        (_plan(version=None), 'bad_version'),
        (_plan(extra=1), 'unknown_field'),
        (_plan(branches=[]), 'empty_plan'),
        (_plan(branches=['detect', 'near_duplicates']), 'unknown_branch'),
        (_plan(branches=['detect', 'detect']), 'duplicate_branch'),
        (_plan(branches=['embed_crops'], crops='none'), 'missing_dependency'),
        (_plan(branches=['embed_frame'], crops='inline'), 'missing_dependency'),
        (_plan(branches=['face_embed']), 'missing_dependency'),
        (_plan(detector=None), 'missing_field'),
        (_plan(embed=None), 'missing_field'),
        (_plan(detector={**DETECTOR, 'input_size': 0}), 'bad_field'),
        (_plan(detector={**DETECTOR, 'letterbox_fill': 256}), 'bad_field'),
        (_plan(detector={**DETECTOR, 'nms': 1}), 'unknown_field'),
        (_plan(embed={**EMBED, 'batch': 32}), 'unknown_field'),
        (_plan(embed={**EMBED, 'crop_recipe': 'letterbox'}), 'unknown_field'),
        (_plan(crop_embed=None), 'missing_field'),
        (_plan(crop_embed={**CROP_EMBED, 'batch': True}), 'bad_field'),
        (_plan(crop_embed={**CROP_EMBED, 'size': 8}), 'bad_field'),
        (_plan(crop_embed={**CROP_EMBED, 'fill': 256}), 'bad_field'),
        (_plan(crop_embed={**CROP_EMBED, 'crop_recipe': 'resize_crop'}), 'bad_field'),
        (_plan(crop_embed={**CROP_EMBED, 'crop_recipe': 'centre_crop'}), 'bad_field'),
        (_plan(crop_embed={**CROP_EMBED, 'extra': 1}), 'unknown_field'),
        (
            _plan(branches=['detect', 'embed_frame'], crop_embed=CROP_EMBED, crops='none'),
            'bad_field',
        ),
        (_plan(branches=['detect', 'embed_crops'], embed=EMBED), 'bad_field'),
        (_plan(crops='thumb'), 'bad_field'),
        (_plan(embed_classes=['car']), 'bad_field'),
        (_plan(branches=['detect', 'embed_frame'], embed_classes=[2]), 'bad_field'),
        (_plan(if_detected={'embed_crops': [2]}), 'condition_on_unconditional'),
        (_plan(if_detected={'ocr': [2]}), 'condition_on_unconditional'),
        (_plan(branches=['ocr'], crops='none', if_detected={'ocr': [2]}), 'missing_field'),
        (_plan(derivatives={'thumb': 256}), 'bad_field'),
    ],
)
def test_a_bad_plan_is_refused_with_its_fault(text: str, fault: str) -> None:
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(text, has_boxes=False)
    assert err.value.fault == fault


def test_stored_boxes_stand_in_for_the_detector() -> None:
    plan = wire.parse_plan(
        _plan(branches=['embed_frame', 'embed_crops'], detector=None, crops='none'), has_boxes=True
    )
    assert plan.branches == ('embed_frame', 'embed_crops')
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(_plan(), has_boxes=True)
    assert err.value.fault == 'boxes_with_detect'
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(
            _plan(branches=['embed_frame'], detector=None, crops='none'), has_boxes=True
        )
    assert err.value.fault == 'unused_boxes'
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(
            _plan(branches=['embed_frame', 'embed_crops'], detector=None, crops='none',
                  embed_classes=[1]),
            has_boxes=True,
        )  # fmt: skip
    assert err.value.fault == 'bad_field'


def test_a_built_branch_may_carry_a_detector_condition() -> None:
    """The engine runs a conditional branch after the detector (``engine._Rounds``)."""
    plan = wire.parse_plan(
        _plan(branches=['detect', 'ocr'], ocr=OCR, if_detected={'ocr': [2, 7]}), has_boxes=False
    )
    assert plan.if_detected == {'ocr': (2, 7)}


def test_every_branch_is_built_and_renditions_are_reported() -> None:
    plan = wire.parse_plan(
        _plan(
            branches=['detect', 'faces', 'face_embed'],
            embed=None,
            faces=FACES,
            crops='none',
            derivatives=[{'name': 'thumb', 'side': 256}],
        ),
        has_boxes=False,
    )
    assert plan.reported() == ('detect', 'faces', 'face_embed', 'derivatives')
    assert {*wire.ENGINE_BRANCHES, wire.DERIVATIVES} == wire.BUILT_BRANCHES


def test_the_faces_plan_parses_and_round_trips() -> None:
    plan = wire.parse_plan(_plan(branches=['faces', 'face_embed'], detector=None, embed=None,
                                 crops='none', faces=FACES), has_boxes=False)  # fmt: skip
    assert plan.faces == wire.FaceSpec(
        'scrfd_u8', 640, 'arcface_u8', 32, 0.5, 0.4, 128, 256, 1920, 160
    )
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    lean = {k: v for k, v in FACES.items() if k not in ('coarse', 'tile_side', 'overlap')}
    plan = wire.parse_plan(_plan(branches=['faces'], detector=None, embed=None, crops='none',
                                 faces=lean), has_boxes=False)  # fmt: skip
    assert plan.faces is not None
    assert (plan.faces.coarse, plan.faces.tile_side, plan.faces.overlap) == (0, 0, 0)
    assert wire.expected_outputs(plan) == (
        'face_boxes',
        'face_scores',
        'face_landmarks',
        'face_blur_sums',
        'face_overflow',
    )


def test_faces_regions_parse_round_trip_and_are_not_written_when_empty() -> None:
    regions = [[0.5, 0.25, 0.75, 0.75], [0, 0, 1, 1]]
    plan = wire.parse_plan(_plan(branches=['faces', 'face_embed'], detector=None, embed=None,
                                 crops='none', faces={**FACES, 'regions': regions}),
                           has_boxes=False)  # fmt: skip
    assert plan.faces is not None
    assert plan.faces.regions == ((0.5, 0.25, 0.75, 0.75), (0.0, 0.0, 1.0, 1.0))
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert '"regions": [[0.5, 0.25, 0.75, 0.75], [0.0, 0.0, 1.0, 1.0]]' in plan.to_json()
    bare = wire.parse_plan(_plan(branches=['faces'], detector=None, embed=None, crops='none',
                                 faces={**FACES, 'regions': []}), has_boxes=False)  # fmt: skip
    assert bare.faces is not None
    assert bare.faces.regions == ()
    assert 'regions' not in bare.to_json()


@pytest.mark.parametrize(
    'regions',
    [
        [[0.1, 0.1, 0.2]],
        [[0.2, 0.1, 0.1, 0.3]],
        [[0.1, 0.3, 0.2, 0.3]],
        [[0.1, 0.1, 1.2, 0.3]],
        [[0.1, 0.1, True, 0.3]],
        [[0.1, 0.1, 0.2, 0.3]] * (wire.MAX_FACE_REGIONS + 1),
        [0.1, 0.1, 0.2, 0.3],
        'all',
    ],
)
def test_bad_faces_regions_are_refused(regions: object) -> None:
    text = _plan(branches=['faces'], detector=None, embed=None, crops='none',
                 faces={**FACES, 'regions': regions})  # fmt: skip
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(text, has_boxes=False)
    assert (caught.value.fault, caught.value.detail) == ('bad_field', 'faces.regions')


@pytest.mark.parametrize(
    ('faces', 'branches', 'fault'),
    [
        (None, ['faces'], 'missing_field'),
        (FACES, ['detect'], 'bad_field'),
        ({**FACES, 'score_min': 1.5}, ['faces'], 'bad_field'),
        ({**FACES, 'nms': '0.4'}, ['faces'], 'bad_field'),
        ({**FACES, 'input_size': 600}, ['faces'], 'bad_field'),
        ({**FACES, 'coarse': 16}, ['faces'], 'bad_field'),
        ({**FACES, 'overlap': 640}, ['faces'], 'bad_field'),
        ({**FACES, 'max_faces': 0}, ['faces'], 'bad_field'),
        ({**FACES, 'tiles': 4}, ['faces'], 'unknown_field'),
        ({k: v for k, v in FACES.items() if k != 'recogniser'}, ['faces'], 'missing_field'),
    ],
)
def test_a_bad_faces_object_is_refused(faces: Any, branches: list[str], fault: str) -> None:
    """Catches a faces branch without its settings, settings for a branch not asked for, and a
    threshold, size or overlap the branch cannot use."""
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(
            _plan(branches=branches, embed=None, crops='none', faces=faces), has_boxes=False
        )
    assert err.value.fault == fault


def test_faces_on_a_person_condition_round_trips_and_needs_the_detector() -> None:
    plan = wire.parse_plan(_plan(branches=['detect', 'faces', 'face_embed'], embed=None,
                                 crops='none', faces=FACES, if_detected={'faces': [0]}),
                           has_boxes=False)  # fmt: skip
    assert plan.if_detected == {'faces': (0,)}
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(_plan(branches=['faces'], detector=None, embed=None, crops='none',
                              faces=FACES, if_detected={'faces': [0]}), has_boxes=False)  # fmt: skip
    assert (err.value.fault, err.value.detail) == ('missing_dependency', 'detect')


def test_branch_status_round_trips_one_entry_per_name() -> None:
    states: dict[str, tuple[wire.BranchState, str]] = {
        'detect': ('ok', ''),
        'embed_crops': ('error', wire.DEPENDENCY_FAILED),
        'ocr': ('not_run', ''),
    }
    text = wire.encode_branch_status(states)
    assert json.loads(text) == {
        'detect': {'status': 'ok'},
        'embed_crops': {'status': 'error', 'reason': 'dependency_failed'},
        'ocr': {'status': 'not_run'},
    }
    assert wire.decode_branch_status(text) == states
    with pytest.raises(ValueError, match='bad status'):
        wire.decode_branch_status('{"detect": {"status": "fine"}}')


def test_expected_outputs_follow_the_branches() -> None:
    full = wire.parse_plan(_plan(), has_boxes=False)
    assert set(wire.expected_outputs(full)) == {
        'det_boxes', 'det_scores', 'det_classes', 'letterbox', 'blur_sums', 'box_exposure',
        'det_source', 'det_letterbox', 'detector_errors', 'whole_embedding', 'crop_embeddings', 'crop_embedded', 'crop_jpegs',
    }  # fmt: skip
    frame_only = wire.parse_plan(
        _plan(branches=['embed_frame'], detector=None, crops='none'), has_boxes=False
    )
    assert wire.expected_outputs(frame_only) == ('whole_embedding',)
    assert set(engine_out.OUTPUT_DATATYPES) >= set(wire.expected_outputs(full))
    assert wire.INPUT_DATATYPES['boxes'] == 'FP64'


# ------------------------------------------------------------------ the ocr branch


def test_the_ocr_spec_parses_with_the_reference_defaults_and_round_trips() -> None:
    plan = wire.parse_plan(
        _plan(branches=['ocr'], detector=None, embed=None, crops='none', ocr=OCR), has_boxes=False
    )
    o = plan.ocr
    assert o is not None
    assert (o.thresh, o.box_thresh, o.unclip_ratio) == (0.2, 0.45, 1.4)  # PP-OCRv6 small yml
    assert (o.det_limit, o.det_max_side, o.det_antialias, o.taps) == ('max', 1920, False, 1)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_ocr_needs_its_spec_and_the_spec_needs_the_branch() -> None:
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(
            _plan(branches=['ocr'], detector=None, embed=None, crops='none'), has_boxes=False
        )
    assert (err.value.fault, err.value.detail) == ('missing_field', 'ocr')
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(_plan(ocr=OCR), has_boxes=False)
    assert (err.value.fault, err.value.detail) == ('bad_field', 'ocr')


@pytest.mark.parametrize(
    ('change', 'fault'),
    [
        ({'batch': 0}, 'bad_field'),
        ({'batch': 17}, 'bad_field'),  # the recogniser profile's maximum
        ({'det_max_side': 1921}, 'bad_field'),  # the detector profile's maximum
        ({'det_limit': 'long'}, 'bad_field'),
        ({'det_antialias': 1}, 'bad_field'),
        ({'thresh': 1.5}, 'bad_field'),
        ({'taps': 9}, 'bad_field'),
        ({'nms': 0.5}, 'unknown_field'),
    ],
)
def test_a_bad_ocr_spec_is_refused(change: dict[str, Any], fault: str) -> None:
    text = _plan(branches=['ocr'], detector=None, embed=None, crops='none', ocr={**OCR, **change})
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(text, has_boxes=False)
    assert err.value.fault == fault


def test_the_ocr_outputs_are_declared_with_their_datatypes() -> None:
    plan = wire.parse_plan(
        _plan(branches=['ocr'], detector=None, embed=None, crops='none', ocr=OCR), has_boxes=False
    )
    names = wire.expected_outputs(plan)
    assert names == (
        'ocr_quads',
        'ocr_texts',
        'ocr_scores',
        'ocr_char_min',
        'ocr_det_scores',
        'ocr_overflow',
    )
    assert [engine_out.OUTPUT_DATATYPES[n] for n in names] == [
        'FP32',
        'BYTES',
        'FP32',
        'FP32',
        'FP32',
        'INT32',
    ]


def test_renditions_are_parsed_with_defaults_and_round_trip() -> None:
    plan = wire.parse_plan(
        _plan(
            derivatives=[
                {'name': 'thumb', 'side': 256},
                {'name': 'grid', 'side': 1024, 'quality': 70},
            ]
        ),
        has_boxes=False,
    )
    assert [(r.name, r.side, r.quality, r.format) for r in plan.derivatives] == [
        ('thumb', 256, 85, 'jpeg'),
        ('grid', 1024, 70, 'jpeg'),
    ]
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert 'derivative_jpegs' in wire.expected_outputs(plan)


@pytest.mark.parametrize(
    'entry',
    [
        {'name': 'thumb'},
        {'name': 'thumb', 'side': 8},
        {'name': 'thumb', 'side': 256, 'quality': 0},
        {'name': 'thumb', 'side': 256, 'format': 'webp'},
        {'name': 'thumb', 'side': 256, 'crop': True},
        {'name': '', 'side': 256},
    ],
)
def test_a_bad_rendition_refuses_the_plan(entry: dict) -> None:
    with pytest.raises(wire.EnginePlanError):
        wire.parse_plan(_plan(derivatives=[entry]), has_boxes=False)


def test_rendition_names_are_unique() -> None:
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(
            _plan(derivatives=[{'name': 'a', 'side': 64}, {'name': 'a', 'side': 128}]),
            has_boxes=False,
        )
    assert err.value.fault == 'bad_field'


_INGEST_TEXT = (
    '{"branches": ["detect", "embed_frame"], "crops": "none", '
    '"detector": {"input_size": 640, "letterbox_fill": 114, "model": "det"}, '
    '"embed": {"model": "pe", "size": 336}, "version": 1}'
)


def test_the_same_key_in_different_objects_is_not_a_duplicate() -> None:
    # the text the quirk cases below are edited from has "model" in both detector and embed
    plan = wire.parse_plan(_INGEST_TEXT, has_boxes=False)
    assert plan.branches == ('detect', 'embed_frame')


@pytest.mark.parametrize('version', ['true', '1.0', '1e0', '1.00', 'false', '"1"', 'null'])
def test_a_version_that_is_not_the_integer_one_is_refused(version: str) -> None:
    text = _INGEST_TEXT.replace('"version": 1', f'"version": {version}')
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(text, has_boxes=False)
    assert err.value.fault == 'bad_version'


@pytest.mark.parametrize('literal', ['NaN', 'Infinity', '-Infinity'])
@pytest.mark.parametrize(
    'old',
    ['"size": 336', '"letterbox_fill": 114', '"version": 1', '"crops": "none"'],
)
def test_a_nan_or_infinity_literal_is_bad_json_wherever_it_stands(old: str, literal: str) -> None:
    key = old.split(':', maxsplit=1)[0]
    text = _INGEST_TEXT.replace(old, f'{key}: {literal}')
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(text, has_boxes=False)
    assert err.value.fault == 'bad_json'


@pytest.mark.parametrize(
    'text',
    [
        _INGEST_TEXT.replace('"version": 1', '"version": 1, "version": 1'),
        _INGEST_TEXT.replace('"crops": "none"', '"crops": "none", "crops": "inline"'),
        _INGEST_TEXT.replace('"size": 336', '"size": 336, "size": 224'),
        _INGEST_TEXT.replace('"model": "det"', '"model": "det", "model": "other"'),
    ],
)
def test_a_duplicate_key_is_bad_json_at_every_depth_even_when_the_values_agree(text: str) -> None:
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(text, has_boxes=False)
    assert err.value.fault == 'bad_json'


BARE = json.dumps({'version': 1, 'branches': []})
IMAGE = '0123456789abcdef0123456789abcdef'
CUT = wire.CutSpec((0.1, 0.2, 0.5, 0.6), pad=0.6, min_side=320, max_side=1024)


def test_a_plan_with_no_branch_is_valid_only_with_derived_work() -> None:
    plan = wire.parse_plan(BARE, has_boxes=False, derived_work=True)
    assert plan.branches == ()
    assert plan.reported() == ()
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(BARE, has_boxes=False, derived_work=False)
    assert err.value.fault == 'empty_plan'
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(BARE, has_boxes=False)
    assert err.value.fault == 'empty_plan', 'derived_work is false unless said'


def test_a_plan_with_no_branch_is_valid_with_renditions_of_its_own() -> None:
    text = _plan(branches=[], detector=None, crops='none', derivatives=[{'name': 't', 'side': 64}])
    plan = wire.parse_plan(text, has_boxes=False, derived_work=False)
    assert plan.branches == ()
    assert [r.name for r in plan.derivatives] == ['t']
    assert plan.reported() == ('derivatives',)
    for fault_text, fault in [
        (_plan(branches=[], crops='none', derivatives=[{'name': 't', 'side': 64}]), 'bad_field'),
        (_plan(branches=[], detector=None, crops='none', derivatives=[]), 'empty_plan'),
    ]:
        with pytest.raises(wire.EnginePlanError) as err:
            wire.parse_plan(fault_text, has_boxes=False)
        assert err.value.fault == fault


@pytest.mark.parametrize(
    ('text', 'has_boxes', 'fault'),
    [
        (_plan(branches=[], detector=None, crops='inline'), False, 'missing_dependency'),
        (BARE, True, 'unused_boxes'),
        (_plan(branches=[], detector=None, crops='none', embed=EMBED), False, 'bad_field'),
        (_plan(branches=[], detector=None, crops='none', faces=FACES), False, 'bad_field'),
        ('{"version": 1, "branches": "none"}', False, 'bad_field'),
    ],
)
def test_derived_work_does_not_relax_the_other_plan_rules(
    text: str, has_boxes: bool, fault: str
) -> None:
    with pytest.raises(wire.EnginePlanError) as err:
        wire.parse_plan(text, has_boxes=has_boxes, derived_work=True)
    assert err.value.fault == fault


def test_the_derived_input_is_the_json_the_engine_reads() -> None:
    spec = wire.DerivedSpec(12, IMAGE, crops=True, cuts=(CUT,), renditions=('grid_360',))
    assert json.loads(spec.to_json()) == {
        'crops': True,
        'cuts': [{'box': [0.1, 0.2, 0.5, 0.6], 'max_side': 1024, 'min_side': 320, 'pad': 0.6}],
        'dir': 'projects/12/derived',
        'image_id': IMAGE,
        'jpeg_class': 'photo',
        'renditions': ['grid_360'],
    }
    assert spec.to_json().startswith('{"crops": true, "cuts": ')  # sorted keys
    # a pad written as an int is still a float on the wire, so it names one file
    assert wire.CutSpec((0, 0, 1, 1), pad=1).to_json()['pad'] == 1.0


@pytest.mark.parametrize(
    'make',
    [
        lambda: wire.DerivedSpec(0, IMAGE),
        lambda: wire.DerivedSpec(12, '42'),
        lambda: wire.DerivedSpec(12, IMAGE, renditions=('huge_9000',)),
        lambda: wire.DerivedSpec(12, IMAGE, jpeg_class='video'),
        lambda: wire.CutSpec((0.5, 0.1, 0.2, 0.6)),
        lambda: wire.CutSpec((0.0, 0.0, 1.5, 1.0)),
        lambda: wire.CutSpec((0.0, 0.0, 1.0, 1.0), pad=2.5),
        lambda: wire.CutSpec((0.0, 0.0, 1.0, 1.0), max_side=8193),
    ],
)
def test_a_derived_input_the_engine_would_refuse_is_refused_here(make: Any) -> None:
    with pytest.raises(ValueError, match=r'.'):
        make()


def test_a_request_with_derived_answers_names_and_not_the_jpegs() -> None:
    plan = wire.parse_plan(_plan(derivatives=[{'name': 'thumb', 'side': 256}]), has_boxes=False)
    plain = wire.expected_outputs(plan)
    assert engine_out.CROP_JPEGS in plain
    assert engine_out.DERIVATIVE_JPEGS in plain
    with_derived = wire.expected_outputs(plan, derived=True)
    assert engine_out.CROP_JPEGS not in with_derived
    assert engine_out.DERIVATIVE_JPEGS not in with_derived
    assert with_derived[-2:] == (engine_out.DERIVED_NAMES, engine_out.THUMBHASH)
    assert engine_out.THUMBHASH not in plain
    assert engine_out.OUTPUT_DATATYPES[engine_out.DERIVED_NAMES] == 'BYTES'
    assert engine_out.OUTPUT_DATATYPES[engine_out.THUMBHASH] == 'BYTES'
    assert wire.INPUT_DATATYPES[wire.DERIVED] == 'BYTES'
    assert wire.DERIVED not in {n for n in wire.INPUT_DATATYPES if n not in wire.OPTIONAL_INPUTS}


def test_a_poster_spec_names_its_jpeg_class_on_the_wire() -> None:
    spec = wire.DerivedSpec(12, IMAGE, renditions=('grid_360',), jpeg_class='poster')
    assert json.loads(spec.to_json())['jpeg_class'] == 'poster'


def test_the_derived_jpeg_class_field_is_in_the_contract() -> None:
    contract = json.loads(
        (Path(__file__).resolve().parents[1] / 'contracts/json/frame_engine_v1.json').read_text()
    )
    assert contract['derived_jpeg_class'] == {
        'field': 'jpeg_class',
        'default': 'photo',
        'classes': [
            {'name': 'photo', 'quality': None, 'chroma': '420'},
            {'name': 'poster', 'quality': 90, 'chroma': '444'},
        ],
    }
    assert contract['derived_jpeg_class']['default'] == wire.DerivedSpec(12, IMAGE).jpeg_class


def test_the_derived_failure_status_and_faults_are_the_contracts() -> None:
    contract = json.loads(
        (Path(__file__).resolve().parents[1] / 'contracts/json/frame_engine_v1.json').read_text()
    )
    statuses = contract['photo_statuses']
    assert statuses[statuses.index('decoder') + 1] == wire.STATUS_DERIVED_FAILED == 'derived_failed'
    assert contract['derived_faults'] == list(wire.DERIVED_FAULTS)
    assert wire.DERIVED_FAULTS[-1] == 'derived_write_failed'


EXTRA = {'model': 'det_b', 'input_size': 640, 'letterbox_fill': 114}
REGION = {**EXTRA, 'model': 'det_region', 'confidence_floor': 0.25}


def test_a_plan_with_later_detectors_round_trips_and_a_one_detector_plan_is_unchanged() -> None:
    plan = wire.parse_plan(
        _plan(more_detectors=[EXTRA, {**EXTRA, 'model': 'det_c', 'embed_classes': [5, 1]}]),
        has_boxes=False,
    )
    assert plan.more_detectors[0] == wire.ExtraDetectorSpec('det_b', 640, 114, None)
    assert plan.more_detectors[1].embed_classes == frozenset({1, 5})
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    one = wire.parse_plan(_plan(), has_boxes=False)
    assert 'more_detectors' not in json.loads(one.to_json())
    assert one.more_detectors == ()


def test_a_plan_holds_at_most_eight_detectors_in_all() -> None:
    seven = [{**EXTRA, 'model': f'det_{i}'} for i in range(wire.MAX_DETECTORS - 1)]
    assert len(wire.parse_plan(_plan(more_detectors=seven), has_boxes=False).more_detectors) == 7
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(
            _plan(more_detectors=[*seven, {**EXTRA, 'model': 'det_8'}]), has_boxes=False
        )
    assert caught.value.fault == 'too_many_detectors'


@pytest.mark.parametrize(
    ('over', 'has_boxes', 'fault', 'detail'),
    [
        ({'more_detectors': []}, False, 'bad_field', 'more_detectors'),
        ({'more_detectors': [{**EXTRA, 'output': 'raw'}]}, False, 'unknown_field', 'more_detectors[0].output'),
        ({'more_detectors': [{**EXTRA, 'output': 'fused'}]}, False, 'unknown_field', 'more_detectors[0].output'),
        ({'more_detectors': [{**EXTRA, 'confidence_floor': 0.25}]}, False, 'unknown_field', 'more_detectors[0].confidence_floor'),
        ({'branches': ['region'], 'detector': None, 'crops': 'none', 'region_detector': {**REGION, 'output': 'raw'}}, True, 'unknown_field', 'region_detector.output'),
        ({'branches': ['region'], 'detector': None, 'crops': 'none', 'region_detector': {**REGION, 'confidence_floor': 1.5}}, True, 'bad_field', 'region_detector.confidence_floor'),
        ({'more_detectors': [{**EXTRA, 'model': DETECTOR['model']}]}, False, 'bad_field', 'more_detectors[0].model'),
        ({'more_detectors': [EXTRA, EXTRA]}, False, 'bad_field', 'more_detectors[1].model'),
        (
            {'branches': ['embed_frame'], 'detector': None, 'crops': 'none', 'more_detectors': [EXTRA]},
            False, 'bad_field', 'more_detectors',
        ),
        (
            {'branches': ['detect'], 'crops': 'none', 'more_detectors': [{**EXTRA, 'embed_classes': [1]}]},
            False, 'bad_field', 'more_detectors[0].embed_classes',
        ),
        ({'branches': ['region'], 'detector': None, 'crops': 'none', 'region_detector': REGION}, False, 'region_detector_needs_boxes', ''),
        ({'branches': ['detect', 'region'], 'crops': 'none', 'region_detector': REGION}, True, 'boxes_with_detect', ''),
        ({'branches': ['region'], 'detector': None, 'crops': 'none'}, True, 'missing_field', 'region_detector'),
        ({'branches': ['embed_frame'], 'detector': None, 'crops': 'none', 'region_detector': REGION}, False, 'bad_field', 'region_detector'),
    ],
)  # fmt: skip
def test_the_later_and_region_detector_rules(
    over: dict[str, Any], has_boxes: bool, fault: str, detail: str
) -> None:
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(_plan(**over), has_boxes=has_boxes)
    assert (caught.value.fault, caught.value.detail) == (fault, detail)


def test_the_branch_region_alone_is_a_plan_with_boxes_and_uses_them() -> None:
    text = _plan(branches=['region'], detector=None, crops='none', region_detector=REGION)
    plan = wire.parse_plan(text, has_boxes=True)
    assert plan.branches == ('region',)
    assert plan.region_detector == wire.RegionDetectorSpec('det_region', 640, 114, 0.25)
    assert wire.parse_plan(plan.to_json(), has_boxes=True) == plan
    assert set(plan.branches) <= wire.BUILT_BRANCHES
    assert wire.expected_outputs(plan) == (
        'region_boxes',
        'region_scores',
        'region_classes',
        'region_counts',
    )


def test_every_detect_answer_carries_the_source_the_letterbox_rows_and_the_errors() -> None:
    plan = wire.parse_plan(_plan(branches=['detect'], crops='none'), has_boxes=False)
    assert wire.expected_outputs(plan) == (
        'det_boxes',
        'det_scores',
        'det_classes',
        'letterbox',
        'blur_sums',
        'box_exposure',
        'det_source',
        'det_letterbox',
        'detector_errors',
    )
    assert engine_out.BOX_EXPOSURE == 'box_exposure'
    assert engine_out.OUTPUT_DATATYPES['box_exposure'] == 'INT64'
    assert engine_out.OUTPUT_DATATYPES['det_source'] == 'INT32'
    assert engine_out.OUTPUT_DATATYPES['det_letterbox'] == 'FP64'
    assert engine_out.OUTPUT_DATATYPES['detector_errors'] == 'BYTES'


def test_a_plan_with_no_branch_holds_no_detector_settings() -> None:
    body = {'version': 1, 'branches': [], 'detector': DETECTOR}
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(json.dumps(body), has_boxes=False, derived_work=True)
    assert (caught.value.fault, caught.value.detail) == ('bad_field', 'detector')
    bare = wire.parse_plan('{"version": 1, "branches": []}', has_boxes=False, derived_work=True)
    assert bare.branches == ()


@pytest.mark.parametrize(
    ('over', 'names'),
    [
        (
            {'branches': ['embed_crops'], 'detector': None, 'crops': 'none'},
            ('crop_embeddings', 'crop_embedded', 'blur_sums', 'box_exposure'),
        ),
        (
            {'branches': ['embed_frame', 'embed_crops'], 'detector': None},
            ('whole_embedding', 'crop_embeddings', 'crop_embedded', 'blur_sums', 'box_exposure',
             'crop_jpegs'),
        ),
        ({'branches': ['region'], 'detector': None, 'crops': 'inline', 'region_detector': REGION},
         ('region_boxes', 'region_scores', 'region_classes', 'region_counts', 'blur_sums',
          'box_exposure', 'crop_jpegs')),
        ({'branches': ['region'], 'detector': None, 'crops': 'none', 'region_detector': REGION},
         ('region_boxes', 'region_scores', 'region_classes', 'region_counts')),
    ],
)  # fmt: skip
def test_blur_sums_answer_the_given_boxes_of_a_plan_that_cuts_crops_from_them(
    over: dict[str, Any], names: tuple[str, ...]
) -> None:
    plan = wire.parse_plan(_plan(**over), has_boxes=True)
    assert wire.expected_outputs(plan) == names


def test_a_plan_with_detect_names_blur_sums_once() -> None:
    plan = wire.parse_plan(_plan(), has_boxes=False)
    assert wire.expected_outputs(plan).count('blur_sums') == 1
    assert wire.expected_outputs(plan).count('box_exposure') == 1


POSE = {'model': 'yolo26_small_pose', 'input_size': 640, 'letterbox_fill': 114}
POSE_OUTPUTS = ('pose_boxes', 'pose_keypoints', 'pose_scores', 'pose_classes')


def test_a_pose_plan_parses_round_trips_and_answers_the_pose_tensors_after_the_detector_s() -> None:
    plan = wire.parse_plan(_plan(branches=['detect', 'pose'], crops='none', pose=POSE),
                           has_boxes=False)  # fmt: skip
    assert plan.branches == ('detect', 'pose')
    assert plan.pose == wire.PoseSpec('yolo26_small_pose', 640, 114)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert wire.expected_outputs(plan)[-4:] == POSE_OUTPUTS
    assert 'pose' in wire.BUILT_BRANCHES
    assert engine_out.OUTPUT_DATATYPES['pose_boxes'] == 'FP32'
    assert engine_out.OUTPUT_DATATYPES['pose_keypoints'] == 'FP32'
    assert engine_out.OUTPUT_DATATYPES['pose_scores'] == 'FP32'
    assert engine_out.OUTPUT_DATATYPES['pose_classes'] == 'INT32'


def test_a_pose_plan_alone_needs_no_detector_and_keeps_its_suppression() -> None:
    suppression = {'conf': 0.4, 'max_det': 20}
    plan = wire.parse_plan(
        _plan(branches=['pose'], detector=None, crops='none',
              pose={**POSE, 'suppression': suppression}),
        has_boxes=False,
    )  # fmt: skip
    assert plan.pose is not None
    assert plan.pose.suppression.conf == 0.4
    assert wire.expected_outputs(plan) == POSE_OUTPUTS
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_a_pose_plan_alone_cuts_crops_and_vectors_from_its_own_boxes() -> None:
    plan = wire.parse_plan(_plan(branches=['pose', 'embed_crops'], detector=None, embed=None,
                                 pose=POSE, crops='inline'), has_boxes=False)  # fmt: skip
    names = wire.expected_outputs(plan)
    assert names.index('pose_boxes') < names.index('crop_embeddings')
    assert names.count('blur_sums') == 1
    assert names.count('box_exposure') == 1
    assert 'det_boxes' not in names
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    jpegs_only = wire.parse_plan(_plan(branches=['pose'], detector=None, embed=None,
                                       pose=POSE, crops='inline'), has_boxes=False)  # fmt: skip
    assert engine_out.CROP_JPEGS in wire.expected_outputs(jpegs_only)


def test_the_crop_list_of_a_plan_with_pose_is_still_cut_from_the_detector() -> None:
    plan = wire.parse_plan(_plan(branches=['detect', 'pose', 'embed_crops'], pose=POSE,
                                 embed=None), has_boxes=False)  # fmt: skip
    names = wire.expected_outputs(plan)
    assert names.index('pose_boxes') < names.index('crop_embeddings')
    assert names.count('blur_sums') == 1
    assert names.count('box_exposure') == 1


@pytest.mark.parametrize(
    ('over', 'has_boxes', 'fault', 'detail'),
    [
        ({'branches': ['pose'], 'detector': None, 'crops': 'none'}, False, 'missing_field', 'pose'),
        ({'branches': ['detect'], 'crops': 'none', 'pose': POSE}, False, 'bad_field', 'pose'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': 'm'}, False, 'bad_field', 'pose'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': {**POSE, 'output': 'raw'}}, False, 'unknown_field', 'pose.output'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': {'model': 'm', 'input_size': 640}}, False, 'missing_field', 'pose.letterbox_fill'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': {**POSE, 'input_size': 31}}, False, 'bad_field', 'pose.input_size'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': {**POSE, 'letterbox_fill': 256}}, False, 'bad_field', 'pose.letterbox_fill'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'none', 'pose': {**POSE, 'suppression': {'conf': 2}}}, False, 'bad_field', 'pose.suppression.conf'),
        ({'branches': ['embed_frame', 'embed_crops', 'pose'], 'detector': None, 'crops': 'none', 'pose': POSE}, True, 'boxes_with_detect', 'pose'),
        ({'branches': ['pose', 'embed_crops'], 'detector': None, 'crops': 'inline', 'pose': POSE, 'embed_classes': [0]}, False, 'bad_field', 'embed_classes'),
        ({'branches': ['embed_crops'], 'detector': None, 'crops': 'inline'}, False, 'missing_dependency', 'detect'),
        ({'branches': ['pose'], 'detector': None, 'crops': 'inline', 'pose': POSE, 'if_detected': {'ocr': [0]}}, False, 'condition_on_unconditional', 'ocr'),
    ],
)  # fmt: skip
def test_the_pose_branch_rules(
    over: dict[str, Any], has_boxes: bool, fault: str, detail: str
) -> None:
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(_plan(**over), has_boxes=has_boxes)
    assert (caught.value.fault, caught.value.detail) == (fault, detail)


# ------------------------------------------------------------------ the classify_crops branch

CLASSIFY = {'model': 'yolo26_small_cls', 'size': 224, 'batch': 32,
            'crop_recipe': 'center_crop_antialias', 'top_k': 1}  # fmt: skip
CLASSIFY_OUTPUTS = ('crop_class_ids', 'crop_class_scores', 'crop_classified')


def _classify(**over: Any) -> str:
    body = {'branches': ['detect', 'classify_crops'], 'crops': 'none', 'crop_classify': CLASSIFY}
    body.update(over)
    return _plan(**body)


def test_a_classify_plan_parses_round_trips_and_answers_its_three_tensors() -> None:
    plan = wire.parse_plan(_classify(), has_boxes=False)
    assert plan.branches == ('detect', 'classify_crops')
    assert plan.crop_classify == wire.CropClassifySpec(
        'yolo26_small_cls', 224, 32, 'center_crop_antialias', 1
    )
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert wire.expected_outputs(plan)[-3:] == CLASSIFY_OUTPUTS
    assert 'classify_crops' in wire.BUILT_BRANCHES
    assert [engine_out.OUTPUT_DATATYPES[n] for n in CLASSIFY_OUTPUTS] == ['INT32', 'FP32', 'BOOL']


def test_a_classify_plan_cuts_from_the_pose_boxes_or_from_the_given_boxes() -> None:
    posed = wire.parse_plan(
        _classify(branches=['pose', 'classify_crops'], detector=None, pose=POSE), has_boxes=False
    )
    assert wire.expected_outputs(posed)[-3:] == CLASSIFY_OUTPUTS
    given = wire.parse_plan(_classify(branches=['classify_crops'], detector=None), has_boxes=True)
    # nothing is embedded and no crop is written, so no blur row is asked for
    assert wire.expected_outputs(given) == CLASSIFY_OUTPUTS


@pytest.mark.parametrize(
    ('over', 'fault', 'detail'),
    [
        ({'branches': ['classify_crops'], 'detector': None}, 'missing_dependency', 'detect'),
        ({'crop_classify': None}, 'missing_field', 'crop_classify'),
        ({'branches': ['detect']}, 'bad_field', 'crop_classify'),
        ({'crop_classify': 'm'}, 'bad_field', 'crop_classify'),
        ({'crop_classify': {**CLASSIFY, 'crop_recipe': 'centre_crop'}}, 'bad_field', 'crop_classify.crop_recipe'),
        ({'crop_classify': {**CLASSIFY, 'top_k': 0}}, 'bad_field', 'crop_classify.top_k'),
        ({'crop_classify': {**CLASSIFY, 'top_k': 6}}, 'bad_field', 'crop_classify.top_k'),
        ({'crop_classify': {**CLASSIFY, 'size': 15}}, 'bad_field', 'crop_classify.size'),
        ({'crop_classify': {**CLASSIFY, 'batch': 0}}, 'bad_field', 'crop_classify.batch'),
        ({'crop_classify': {**CLASSIFY, 'fill': 0}}, 'unknown_field', 'crop_classify.fill'),
        *[
            ({'crop_classify': {k: v for k, v in CLASSIFY.items() if k != name}}, 'missing_field', f'crop_classify.{name}')
            for name in ('model', 'size', 'batch', 'crop_recipe', 'top_k')
        ],
    ],
)  # fmt: skip
def test_the_classify_branch_rules(over: dict[str, Any], fault: str, detail: str) -> None:
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(_classify(**over), has_boxes=False)
    assert (caught.value.fault, caught.value.detail) == (fault, detail)


# ------------------------------------------------------------------ the obb branch (rotated boxes)

OBB = {'model': 'yolo26_small_obb', 'input_size': 1024, 'letterbox_fill': 114}
OBB_OUTPUTS = ('obb_corners', 'obb_boxes', 'obb_scores', 'obb_classes')


def _obb(**over: Any) -> str:
    body = {'branches': ['obb'], 'detector': None, 'embed': None, 'crops': 'none', 'obb': OBB}
    body.update(over)
    return _plan(**body)


def test_an_obb_plan_parses_round_trips_and_answers_its_four_tensors() -> None:
    plan = wire.parse_plan(_obb(), has_boxes=False)
    assert plan.branches == ('obb',)
    assert plan.obb == wire.ObbSpec('yolo26_small_obb', 1024, 114)
    assert type(plan.obb) is wire.ObbSpec
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert wire.expected_outputs(plan) == OBB_OUTPUTS
    assert 'obb' in wire.BUILT_BRANCHES
    assert [engine_out.OUTPUT_DATATYPES[n] for n in OBB_OUTPUTS] == [
        'FP32',
        'FP32',
        'FP32',
        'INT32',
    ]


def test_an_obb_plan_carries_its_own_suppression() -> None:
    held = {**OBB, 'suppression': {'conf': 0.4, 'max_det': 10}}
    plan = wire.parse_plan(_obb(obb=held), has_boxes=False)
    assert plan.obb is not None
    assert (plan.obb.suppression.conf, plan.obb.suppression.max_det) == (0.4, 10)
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan


def test_an_obb_plan_cuts_its_crops_from_the_rotated_boxes() -> None:
    embedded = wire.parse_plan(
        _plan(branches=['obb', 'embed_crops'], detector=None, embed=None, obb=OBB), has_boxes=False
    )
    names = wire.expected_outputs(embedded)
    assert names.index('obb_boxes') < names.index('crop_embeddings')
    assert names.count('blur_sums') == 1
    assert names.count('box_exposure') == 1
    jpegs_only = wire.parse_plan(_obb(crops='inline'), has_boxes=False)
    assert wire.expected_outputs(jpegs_only) == (
        *OBB_OUTPUTS,
        'blur_sums',
        'box_exposure',
        'crop_jpegs',
    )


def test_the_classifier_takes_the_rotated_boxes_as_its_box_source() -> None:
    plan = wire.parse_plan(
        _classify(branches=['obb', 'classify_crops'], detector=None, embed=None, obb=OBB),
        has_boxes=False,
    )
    assert wire.expected_outputs(plan)[-3:] == CLASSIFY_OUTPUTS


@pytest.mark.parametrize(
    ('over', 'has_boxes', 'fault', 'detail'),
    [
        ({'obb': None}, False, 'missing_field', 'obb'),
        ({'branches': ['detect'], 'detector': DETECTOR}, False, 'bad_field', 'obb'),
        ({'obb': 'm'}, False, 'bad_field', 'obb'),
        ({'obb': {**OBB, 'angle': 0}}, False, 'unknown_field', 'obb.angle'),
        ({'obb': {'model': 'm', 'input_size': 1024}}, False, 'missing_field', 'obb.letterbox_fill'),
        ({'obb': {**OBB, 'model': ''}}, False, 'bad_field', 'obb.model'),
        ({'obb': {**OBB, 'input_size': 31}}, False, 'bad_field', 'obb.input_size'),
        ({'obb': {**OBB, 'letterbox_fill': 256}}, False, 'bad_field', 'obb.letterbox_fill'),
        ({'obb': {**OBB, 'suppression': {'conf': 2}}}, False, 'bad_field', 'obb.suppression.conf'),
        ({'branches': ['embed_crops', 'obb']}, True, 'boxes_with_detect', 'obb'),
    ],
)
def test_the_obb_branch_rules(
    over: dict[str, Any], has_boxes: bool, fault: str, detail: str
) -> None:
    with pytest.raises(wire.EnginePlanError) as caught:
        wire.parse_plan(_obb(**over), has_boxes=has_boxes)
    assert (caught.value.fault, caught.value.detail) == (fault, detail)
