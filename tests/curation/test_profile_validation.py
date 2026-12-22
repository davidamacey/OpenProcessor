"""Region-profile validation (any_domain_plan.md §4.3) --
``src.services.config_store.profile_validation.validate_profile``.

Deviation note: the plan's §4.3 table names a ``segmenter_min_score``
field; ``DetectionProfile`` has no such field -- ``confidence_floor``
"doubles as the selection floor" for the segmenter leg (its own
docstring). The range test below exercises the real field name.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from _region_profile_fixture import EXAMPLE_LICENSE_PLATE_PROFILE

from src.config import DetectionProfile
from src.services.config_store.profile_field_checks import PROFILE_FIELD_RANGES
from src.services.config_store.profile_validation import validate_profile


def _body(*, profile: DetectionProfile | None = None, **overrides: Any) -> dict[str, Any]:
    from dataclasses import asdict

    base = profile or DetectionProfile(name='p')
    raw = asdict(base)
    raw.pop('name')
    for key, value in raw.items():
        if isinstance(value, frozenset):
            raw[key] = sorted(value)
        elif isinstance(value, tuple):
            raw[key] = list(value)
    raw.update(overrides)
    return raw


async def _always_reachable() -> list[dict[str, Any]]:
    return [
        {'name': 'my_detector', 'state': 'READY', 'version': '1'},
        {'name': 'my_recogniser', 'state': 'READY', 'version': '1'},
        {'name': 'paddleocr_det_trt_uint8', 'state': 'READY', 'version': '1'},
        {'name': 'paddleocr_rec_trt_uint8', 'state': 'READY', 'version': '1'},
    ]


async def _always_unreachable() -> list[dict[str, Any]]:
    raise ConnectionError('The frame engine down')


async def _segmenter_ready() -> tuple[str, str | None]:
    return 'ready', None


async def _segmenter_down() -> tuple[str, str | None]:
    return 'unavailable', 'connection refused'


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_valid_segmenter_only_profile_has_zero_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')
    body = _body(
        segmenter_text_prompt='wheel',
        detector_model='',
        display_name='X',
        display_name_singular='x',
        text_reader='none',
    )
    report = _run(
        validate_profile(
            None, body, get_repository_index=_always_reachable, segmenter_health=_segmenter_ready
        )
    )
    assert report.errors == [], report.errors


def test_no_candidate_source_when_no_detector_and_no_prompt() -> None:
    body = _body(detector_model='', segmenter_text_prompt='')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(e.code == 'no_candidate_source' for e in report.errors)


def test_profile_name_invalid() -> None:
    report = _run(validate_profile('Not Valid', _body()))
    assert any(e.code == 'profile_name_invalid' for e in report.errors)


def test_profile_name_reserved() -> None:
    report = _run(validate_profile('off', _body()))
    assert any(e.code == 'profile_name_reserved' for e in report.errors)


def test_name_conflict_is_report_issue() -> None:
    report = _run(validate_profile('taken', _body(), existing_names=frozenset({'taken'})))
    assert any(e.code == 'name_conflict' for e in report.errors)


def test_profile_field_unknown() -> None:
    body = _body()
    body['not_a_real_field'] = 1
    report = _run(validate_profile(None, body))
    assert any(e.code == 'profile_field_unknown' for e in report.errors)


@pytest.mark.parametrize(
    'key',
    [
        'ocr_pipeline_model',
        'ocr_det_model',
        'ocr_det_version',
        'ocr_det_input_size',
        'ocr_det_prob_floor',
        'aspect_min',
        'aspect_max',
    ],
)
def test_retired_ocr_det_field_is_rejected_with_a_clear_message(key: str) -> None:
    body = _body()
    body[key] = 1
    report = _run(validate_profile(None, body))
    errors = [e for e in report.errors if e.code == 'profile_field_unknown']
    assert errors
    assert key in errors[0].message
    assert 'retired' in errors[0].message


@pytest.mark.parametrize(
    'key', ['ocr_pipeline_model', 'ocr_det_model', 'ocr_det_input_size', 'aspect_min', 'aspect_max']
)
def test_stored_profile_with_retired_field_fails_to_load(key: str) -> None:
    from src.services.detection.profile_registry import region_profile_from_dict

    with pytest.raises(ValueError, match='retired'):
        region_profile_from_dict({'name': 'old', key: 1}, source='stored')


def test_region_class_name_invalid() -> None:
    body = _body(region_class_name='Not Valid!')
    report = _run(validate_profile(None, body))
    assert any(e.code == 'region_class_name_invalid' for e in report.errors)


def test_text_reader_invalid() -> None:
    body = _body()
    body['text_reader'] = 'not_a_mode'
    report = _run(validate_profile(None, body))
    assert any(e.code == 'text_reader_invalid' for e in report.errors)


def test_text_regex_invalid() -> None:
    body = _body(text_charset='[invalid(')
    report = _run(validate_profile(None, body))
    assert any(e.code == 'text_regex_invalid' for e in report.errors)


@pytest.mark.parametrize(
    'confusables',
    [{'OO': '0'}, {'O': '0', '0': 'Q'}, {'O': 'a'}],
)
def test_text_confusables_invalid(confusables: dict[str, str]) -> None:
    body = _body(text_charset='[A-Z0-9]', text_confusables=confusables)
    report = _run(validate_profile(None, body))
    assert any(e.code == 'text_confusables_invalid' for e in report.errors)


def test_text_confusables_valid() -> None:
    body = _body(text_charset='[A-Z0-9]', text_confusables={'O': '0', 'I': '1'})
    report = _run(validate_profile(None, body))
    assert not any(e.code == 'text_confusables_invalid' for e in report.errors)


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('max_regions_per_item', 0),
        ('max_regions_per_item', 65),
        ('confidence_floor', 1.1),
        ('region_nms_iou', 0),
        ('gate_hit_window', 0),
        ('gate_hit_miss_threshold', 0),
        ('gate_hit_sample_floor', 1.5),
    ],
)
def test_field_ranges_out_of_bounds(field: str, value: float) -> None:
    overrides: dict[str, Any] = {field: value}
    body = _body(**overrides)
    report = _run(validate_profile(None, body))
    matches = [e for e in report.errors if e.code == 'profile_field_range' and e.field == field]
    assert matches, f'{field}={value} should be a profile_field_range error; got {report.errors}'


def test_schema_row_min_max_equal_validator_range() -> None:
    for lo, hi in PROFILE_FIELD_RANGES.values():
        assert lo is not None
        assert hi is not None
        assert lo <= hi


def test_max_regions_per_item_never_exceeds_the_box_bound() -> None:
    from src.config.box_limit import MAX_BOXES_PER_ITEM

    assert PROFILE_FIELD_RANGES['max_regions_per_item'][1] <= MAX_BOXES_PER_ITEM


def test_input_size_must_be_multiple_of_32() -> None:
    body = _body(input_size=100)
    report = _run(validate_profile(None, body))
    assert any(e.code == 'profile_field_range' and e.field == 'input_size' for e in report.errors)


def test_gate_miss_threshold_cannot_exceed_its_window() -> None:
    body = _body(gate_hit_rate=True, gate_hit_window=10, gate_hit_miss_threshold=11)
    report = _run(validate_profile(None, body))
    assert any(
        e.code == 'profile_field_range' and e.field == 'gate_hit_miss_threshold'
        for e in report.errors
    )
    ok = _run(validate_profile(None, _body(gate_hit_rate=True)))
    assert not [e for e in ok.errors if e.field and e.field.startswith('gate_')]


def test_auto_confirm_area_frac_range() -> None:
    body = _body(auto_confirm_area_frac=[0.5, 0.1])
    report = _run(validate_profile(None, body))
    assert any(
        e.code == 'profile_field_range' and e.field == 'auto_confirm_area_frac'
        for e in report.errors
    )


def test_letterbox_fill_range() -> None:
    body = _body(letterbox_fill=[114, 300, -1])
    report = _run(validate_profile(None, body))
    assert any(
        e.code == 'profile_field_range' and e.field == 'letterbox_fill' for e in report.errors
    )


def test_detector_model_not_found() -> None:
    body = _body(detector_model='nonexistent_model')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(e.code == 'detector_model_not_found' for e in report.errors)


def test_detector_model_not_ready_warns_on_save() -> None:
    async def _index() -> list[dict[str, Any]]:
        return [{'name': 'my_detector', 'state': 'LOADING'}]

    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(validate_profile(None, body, get_repository_index=_index))
    assert any(w.code == 'detector_model_not_ready' for w in report.warnings)
    assert report.ok  # a warning never blocks save


def test_detector_model_not_ready_errors_on_activation_unless_force() -> None:
    async def _index() -> list[dict[str, Any]]:
        return [{'name': 'my_detector', 'state': 'LOADING'}]

    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(validate_profile(None, body, get_repository_index=_index, for_activation=True))
    assert not report.ok
    issue = next(e for e in report.errors if e.code == 'detector_model_not_ready')
    assert issue.bypassable is True
    assert report.force_allowed is True


async def _unloaded_index() -> list[dict[str, Any]]:
    return [
        {**row, 'state': 'UNAVAILABLE', 'reason': 'unloaded'} for row in await _always_reachable()
    ]


@pytest.mark.parametrize('for_activation', [False, True])
def test_models_that_load_on_their_next_use_raise_no_issue(for_activation: bool) -> None:
    async def config(model: str) -> dict[str, Any]:
        return {
            'name': model,
            'input': [{'name': 'x', 'data_type': 'TYPE_UINT8'}],
            'output': [{'name': 'output0', 'dims': ['300', '6']}],
        }

    body = _body(
        detector_model='my_detector', text_reader='ocr', ocr_rec_model='paddleocr_rec_trt_uint8'
    )
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_unloaded_index,
            get_model_config=config,
            for_activation=for_activation,
        )
    )
    codes = {i.code for i in [*report.errors, *report.warnings]}
    assert not {c for c in codes if c.startswith(('detector_model', 'ocr_model'))}, codes


def test_an_unloaded_detector_with_another_head_is_refused() -> None:
    report = _run(
        validate_profile(
            None,
            _body(detector_model='my_detector', text_reader='none'),
            get_repository_index=_unloaded_index,
            get_model_config=_config_with_outputs('output0', dims=('5', '8400')),
        )
    )
    assert [e.code for e in report.errors] == ['detector_model_unusable']


def _config_with_outputs(*names: str, dims: tuple[str, ...] = ('300', '6')) -> Any:
    async def _config(_model: str) -> dict[str, Any] | None:
        return {'name': 'my_detector', 'output': [{'name': n, 'dims': list(dims)} for n in names]}

    return _config


def test_detector_without_output0_is_rejected_at_activation() -> None:
    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_config_with_outputs('end2end_boxes'),
            for_activation=True,
        )
    )
    assert not report.ok
    issue = next(e for e in report.errors if e.code == 'detector_model_unusable')
    assert 'output0' in issue.message
    assert issue.bypassable is False
    assert report.force_allowed is False


def test_detector_with_output0_activates() -> None:
    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_config_with_outputs('output0'),
            for_activation=True,
        )
    )
    assert not any(e.code == 'detector_model_unusable' for e in report.errors)


@pytest.mark.parametrize(
    ('dims', 'for_activation'),
    [(('5', '8400'), False), (('5', '8400'), True), (('300', '5'), False), ((), False)],
)
def test_detector_with_a_raw_head_is_an_error_on_every_save_naming_the_way_to_fix_it(
    dims: tuple[str, ...], for_activation: bool
) -> None:
    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_config_with_outputs('output0', dims=dims),
            for_activation=for_activation,
        )
    )
    assert not report.ok
    issue = next(e for e in report.errors if e.code == 'detector_model_unusable')
    assert str([int(d) for d in dims]) in issue.message
    assert 'upload the model again' in issue.message
    assert './openprocessor models install --only yolo' in issue.message
    assert issue.field == 'detector_model'
    assert issue.bypassable is False


def test_detector_with_the_fused_head_saves_without_a_head_issue() -> None:
    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_config_with_outputs('output0', dims=('300', '6')),
        )
    )
    assert report.ok
    assert not any(i.code == 'detector_model_unusable' for i in [*report.errors, *report.warnings])


def test_detector_config_unreadable_fails_closed_at_activation() -> None:
    async def _none(_model: str) -> None:
        return None

    body = _body(detector_model='my_detector', text_reader='none')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_none,
            for_activation=True,
        )
    )
    assert any(e.code == 'detector_model_unusable' for e in report.errors)


def test_frame_engine_unreachable_warns_on_save_errors_on_activation() -> None:
    body = _body(detector_model='my_detector')
    report = _run(validate_profile(None, body, get_repository_index=_always_unreachable))
    assert any(w.code == 'frame_engine_unreachable' for w in report.warnings)
    report_act = _run(
        validate_profile(None, body, get_repository_index=_always_unreachable, for_activation=True)
    )
    assert any(e.code == 'frame_engine_unreachable' for e in report_act.errors)
    assert report_act.force_allowed is True


def test_segmenter_prompt_empty_error_when_sole_leg() -> None:
    body = _body(detector_model='', segmenter_text_prompt='')
    report = _run(validate_profile(None, body))
    assert any(e.code == 'segmenter_prompt_empty' for e in report.errors)


def test_segmenter_prompt_too_long() -> None:
    body = _body(segmenter_text_prompt='x' * 201, detector_model='m')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(e.code == 'segmenter_prompt_too_long' for e in report.errors)


def test_segmenter_prompt_too_many_phrases() -> None:
    body = _body(segmenter_text_prompt=','.join(['a'] * 9), detector_model='m')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(e.code == 'segmenter_prompt_too_many_phrases' for e in report.errors)


def test_segmenter_prompt_multiline() -> None:
    body = _body(segmenter_text_prompt='a\nb', detector_model='m')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(e.code == 'segmenter_prompt_multiline' for e in report.errors)


def test_segmenter_not_configured_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_SEGMENTER_URL', raising=False)
    body = _body(segmenter_text_prompt='wheel', detector_model='m')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(w.code == 'segmenter_not_configured' for w in report.warnings)


def test_segmenter_unreachable_warns_then_errors_on_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')
    body = _body(segmenter_text_prompt='wheel', detector_model='m')
    report = _run(
        validate_profile(
            None, body, get_repository_index=_always_reachable, segmenter_health=_segmenter_down
        )
    )
    assert any(w.code == 'segmenter_unreachable' for w in report.warnings)
    report_act = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            segmenter_health=_segmenter_down,
            for_activation=True,
        )
    )
    assert any(e.code == 'segmenter_unreachable' for e in report_act.errors)


def test_ocr_model_not_found() -> None:
    body = _body(text_reader='ocr', ocr_rec_model='missing_recogniser')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(e.code == 'ocr_model_not_found' for e in report.errors)


def test_a_profile_naming_another_ready_recogniser_validates() -> None:
    body = _body(text_reader='ocr', ocr_rec_model='my_recogniser')
    index = _index_without('paddleocr_rec_trt_uint8')
    report = _run(validate_profile(None, body, get_repository_index=index, for_activation=True))
    assert not [e for e in report.errors if e.code.startswith('ocr_model_')]


def test_a_text_profile_without_a_recogniser_is_refused() -> None:
    body = _body(text_reader='ocr', ocr_rec_model='')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert [
        e for e in report.errors if e.code == 'ocr_model_not_found' and e.field == 'ocr_rec_model'
    ]


def _index_without(*names: str, failed: str | None = None) -> Any:
    """The index without ``names``, or with them as loads that failed for the reason ``failed``."""

    async def index() -> list[dict[str, Any]]:
        rows = await _always_reachable()
        if failed is None:
            return [r for r in rows if r['name'] not in names]
        broken = {'state': 'UNAVAILABLE', 'reason': failed}
        return [{**r, **broken} if r['name'] in names else r for r in rows]

    return index


def test_text_profile_validates_on_the_engine_ocr_models_alone() -> None:
    body = _body(text_reader='ocr')
    report = _run(
        validate_profile(None, body, get_repository_index=_always_reachable, for_activation=True)
    )
    assert not [e for e in report.errors if e.code.startswith('ocr_model_')]


def test_text_profile_is_refused_naming_an_engine_ocr_model_that_is_missing() -> None:
    body = _body(text_reader='ocr')
    index = _index_without('paddleocr_rec_trt_uint8')
    report = _run(validate_profile(None, body, get_repository_index=index))
    errors = [e for e in report.errors if e.code == 'ocr_model_not_found']
    assert [e for e in errors if 'paddleocr_rec_trt_uint8' in e.message]


def test_text_profile_activation_is_refused_while_an_engine_ocr_model_is_not_ready() -> None:
    body = _body(text_reader='ocr')
    index = _index_without('paddleocr_det_trt_uint8', failed='failed to load: bad plan')
    report = _run(validate_profile(None, body, get_repository_index=index, for_activation=True))
    errors = [e for e in report.errors if e.code == 'ocr_model_not_ready']
    assert [e for e in errors if 'paddleocr_det_trt_uint8' in e.message]


def _ocr_config(data_type: str, *, only: str | None = None) -> Any:
    """``GET /v2/models/<m>/config``; ``only`` limits ``data_type`` to that model, the rest are uint8."""

    async def config(name: str) -> dict[str, Any]:
        kind = data_type if only in (None, name) else 'TYPE_UINT8'
        return {'input': [{'name': 'x', 'data_type': kind, 'dims': ['3', '-1', '-1']}]}

    return config


def test_an_ocr_recogniser_with_a_float_input_is_refused_naming_it() -> None:
    body = _body(text_reader='ocr', ocr_rec_model='my_recogniser')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_ocr_config('TYPE_FP32', only='my_recogniser'),
        )
    )
    errors = [e for e in report.errors if e.code == 'ocr_model_unusable']
    assert [e.field for e in errors] == ['ocr_rec_model']
    assert 'my_recogniser' in errors[0].message
    assert 'TYPE_FP32' in errors[0].message
    assert not report.force_allowed


def test_the_engine_ocr_detector_with_a_float_input_is_refused_naming_it() -> None:
    body = _body(text_reader='ocr')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_ocr_config('TYPE_FP32', only='paddleocr_det_trt_uint8'),
        )
    )
    errors = [e for e in report.errors if e.code == 'ocr_model_unusable']
    assert [e.field for e in errors] == ['text_reader']
    assert 'paddleocr_det_trt_uint8' in errors[0].message


def test_the_engine_ocr_models_with_a_uint8_input_validate() -> None:
    body = _body(text_reader='ocr')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=_ocr_config('TYPE_UINT8'),
            for_activation=True,
        )
    )
    assert not [e for e in report.errors if e.code.startswith('ocr_model_')]


def test_an_ocr_model_whose_config_cannot_be_read_is_refused_for_activation() -> None:
    async def unreadable(_name: str) -> None:
        return None

    body = _body(text_reader='ocr')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            get_model_config=unreadable,
            for_activation=True,
        )
    )
    assert [e for e in report.errors if e.code == 'ocr_model_unusable']


def test_vlm_not_configured_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_VLM_URL', raising=False)
    body = _body(text_reader='vlm', ocr_rec_model='')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(w.code == 'vlm_not_configured' for w in report.warnings)


def test_text_fields_ignored_when_text_reader_none() -> None:
    body = _body(text_reader='none', text_uppercase=True)
    report = _run(validate_profile(None, body))
    assert any(w.code == 'text_fields_ignored' for w in report.warnings)


def test_display_name_missing_warning() -> None:
    body = _body(display_name='', display_name_singular='')
    report = _run(validate_profile(None, body, get_repository_index=_always_reachable))
    assert any(w.code == 'display_name_missing' for w in report.warnings)


def test_parent_class_unknown_warning() -> None:
    body = _body(parent_classes=['not_a_class'])
    report = _run(
        validate_profile(
            None, body, get_repository_index=_always_reachable, class_names=frozenset({'car'})
        )
    )
    assert any(w.code == 'parent_class_unknown' for w in report.warnings)


def test_example_license_plate_profile_has_zero_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')
    body = _body(profile=EXAMPLE_LICENSE_PLATE_PROFILE, detector_model='my_detector')
    report = _run(
        validate_profile(
            None, body, get_repository_index=_always_reachable, segmenter_health=_segmenter_ready
        )
    )
    assert report.errors == [], report.errors


def test_activating_n4_profile_against_flat_active_pack_is_never_bypassable() -> None:
    from src.services.labeling.vlm_prompts import GENERIC_REGION_PACK, PromptPack

    flat_pack = PromptPack(
        **{
            **GENERIC_REGION_PACK.to_dict(),
            'combined_system': 'Return class_id, class_confidence, region_visible, '
            'region_bbox_correct, region_confidence.',
            'combined_user_template': '{class_block}{region_block}Answer with the fields above.',
        }
    )
    body = _body(max_regions_per_item=4, detector_model='m', segmenter_text_prompt='')
    report = _run(
        validate_profile(
            None,
            body,
            get_repository_index=_always_reachable,
            for_activation=True,
            active_pack=flat_pack,
        )
    )
    issue = next(e for e in report.errors if e.code == 'pack_multi_region_keys_missing')
    assert issue.bypassable is False


def test_old_stored_profile_with_removed_aspect_keys_is_skipped_not_fatal(monkeypatch) -> None:
    """A dev-index profile saved before ``aspect_min``/``aspect_max`` were dropped
    must not break the registry: it is skipped with a warning and the others load."""
    from dataclasses import replace

    from src.services.config_store.snapshot import StoredConfig
    from src.services.config_store.store import get_config_store
    from src.services.detection.profile_registry import _stored_profiles

    store = get_config_store()
    old = StoredConfig(
        kind='profile',
        name='old',
        revision=1,
        body={**_body(), 'aspect_min': 1.2, 'aspect_max': 8.0},
    )
    fine = StoredConfig(kind='profile', name='fine', revision=1, body=_body())
    monkeypatch.setattr(
        store, 'current', replace(store.current, profiles={'old': old, 'fine': fine})
    )

    assert set(_stored_profiles()) == {'fine'}
