"""Which Triton models /health requires, and how it judges them."""

from __future__ import annotations

import pytest

from src.config.settings import TritonModelConfig
from src.services.models import model_readiness as mr
from tests._fake_args import fake_as


def _entry(name: str, state: str, reason: str = '', version: str = '1') -> dict[str, str]:
    return {'name': name, 'version': version, 'state': state, 'reason': reason}


def test_default_required_models_cover_core_and_pe_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    required = mr.required_model_names()
    assert 'yolo26_small_trt' in required
    assert 'yolov11_small_trt_end2end' not in required
    # The frame engine runs the uint8 face builds; the FP32 pair is not preloaded, so it is not required.
    assert 'scrfd_10g_bnkps_uint8' in required
    assert 'arcface_w600k_r50_uint8' in required
    assert 'scrfd_10g_bnkps' not in required
    assert 'arcface_w600k_r50' not in required
    assert 'pe_image_encoder' in required
    assert 'pe_crop_encoder' in required
    # OCR is skipped by the minimal profile, so it is not required by default.
    assert 'paddleocr_det_trt_uint8' not in required


@pytest.mark.parametrize(
    ('key', 'core', 'not_core'),
    [
        (
            'pe',
            ['pe_text_encoder'],
            ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'],
        ),
        (
            'mobileclip',
            ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'],
            ['pe_text_encoder'],
        ),
    ],
)
def test_the_default_list_holds_the_chosen_core_encoders_models_and_keeps_pe_for_curation(
    monkeypatch: pytest.MonkeyPatch, key: str, core: list[str], not_core: list[str]
) -> None:
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)
    required = mr.required_model_names()
    assert all(m in required for m in core)
    assert not any(m in required for m in not_core)
    assert 'pe_image_encoder' in required
    assert 'pe_crop_encoder' in required
    assert len(required) == len(set(required))


@pytest.mark.parametrize(
    ('tiers', 'key', 'pe_required'),
    [
        ('core,cropwright,render', 'mobileclip', False),
        ('core,curation,cropwright,render', 'mobileclip', True),
        ('core,cropwright,render', 'pe', True),
        (None, 'mobileclip', True),
    ],
)
def test_the_pe_models_are_required_only_with_the_curation_tier_or_the_pe_encoder(
    monkeypatch: pytest.MonkeyPatch, tiers: str | None, key: str, pe_required: bool
) -> None:
    """A library-only install on MobileCLIP loads no PE model, so none may hold /ready hostage."""
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)
    if tiers is None:
        monkeypatch.delenv('OP_TIERS', raising=False)
    else:
        monkeypatch.setenv('OP_TIERS', tiers)
    required = mr.required_model_names()
    assert ('pe_image_encoder' in required) is pe_required
    assert ('pe_crop_encoder' in required) is pe_required
    assert ('mobileclip2_s2_image_encoder' in required) is (key == 'mobileclip')
    if not pe_required:
        assert not any(m.startswith('pe_') for m in required)


def test_an_installer_written_list_wins_over_the_tier_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_REQUIRED_MODELS', 'pe_image_encoder')
    monkeypatch.setenv('OP_TIERS', 'core,cropwright,render')
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    # the tier rule adds nothing; only the active encoder's engines join the written list
    assert mr.required_model_names() == ['pe_image_encoder', *mr.active_core_models()]


def test_env_overrides_the_required_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_REQUIRED_MODELS', ' a_model , b_model ,')
    assert mr.required_model_names() == ['a_model', 'b_model', *mr.active_core_models()]


def test_a_written_list_never_drops_the_active_core_encoders_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The installer writes OP_REQUIRED_MODELS for the encoder chosen at install time; a later
    # switch to mobileclip must still require its engines.
    monkeypatch.setenv('OP_REQUIRED_MODELS', 'yolov11_small_trt_end2end,pe_image_encoder')
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    required = mr.required_model_names()
    assert 'mobileclip2_s2_image_encoder' in required
    assert 'mobileclip2_s2_text_encoder' in required
    assert 'yolov11_small_trt_end2end' in required
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')
    assert 'mobileclip2_s2_image_encoder' not in mr.required_model_names()
    assert 'pe_crop_encoder' in mr.required_model_names()


def test_blank_env_means_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_REQUIRED_MODELS', '')
    assert 'pe_image_encoder' in mr.required_model_names()


def test_all_ready_reports_no_failures() -> None:
    index = [_entry('a', 'READY'), _entry('b', 'READY')]
    assert mr.models_not_ready(index, ['a', 'b']) == []


def test_unavailable_model_is_named_with_state_and_reason() -> None:
    index = [_entry('a', 'READY'), _entry('b', 'UNAVAILABLE', 'unable to load plan file')]
    bad = mr.models_not_ready(index, ['a', 'b'])
    assert bad == [{'name': 'b', 'state': 'UNAVAILABLE', 'reason': 'unable to load plan file'}]


def test_model_missing_from_index_is_not_ready() -> None:
    bad = mr.models_not_ready([_entry('a', 'READY')], ['a', 'ghost'])
    assert [b['name'] for b in bad] == ['ghost']
    assert bad[0]['state'] == 'MISSING'


def test_one_ready_version_is_enough() -> None:
    index = [_entry('a', 'UNAVAILABLE', version='1'), _entry('a', 'READY', version='2')]
    assert mr.models_not_ready(index, ['a']) == []


def test_models_outside_the_required_list_are_ignored() -> None:
    index = [_entry('a', 'READY'), _entry('ocr', 'UNAVAILABLE')]
    assert mr.models_not_ready(index, ['a']) == []


# ---- on-demand models: loadable is enough, a missing or failed one is still not ready ----

UNLOADED = _entry('pe_crop_encoder', 'UNAVAILABLE', 'unloaded')


def test_an_unloaded_on_demand_model_does_not_fail_the_required_set_a_missing_one_does() -> None:
    index = [_entry('a', 'READY'), UNLOADED]
    assert mr.models_not_ready(index, ['a', 'pe_crop_encoder'], on_demand=['pe_crop_encoder']) == []
    bad = mr.models_not_ready(index, ['a', 'ghost'], on_demand=['ghost'])
    assert [(b['name'], b['state']) for b in bad] == [('ghost', 'MISSING')]


def test_an_on_demand_model_whose_load_failed_is_still_not_ready() -> None:
    index = [_entry('a', 'READY'), _entry('b', 'UNAVAILABLE', 'failed to load: bad plan')]
    bad = mr.models_not_ready(index, ['a', 'b'], on_demand=['b'])
    assert [b['name'] for b in bad] == ['b']


@pytest.mark.parametrize('state', ['LOADING', 'UNLOADING'])
def test_an_on_demand_model_in_the_middle_of_a_load_or_unload_is_not_a_failure(state: str) -> None:
    assert mr.models_not_ready([_entry('b', state)], ['b'], on_demand=['b']) == []


def test_a_preloaded_model_must_still_be_ready_whatever_its_state() -> None:
    bad = mr.models_not_ready([UNLOADED], ['pe_crop_encoder'], on_demand=[])
    assert [b['name'] for b in bad] == ['pe_crop_encoder']


def test_the_unloaded_on_demand_models_are_the_ones_the_index_does_not_show_ready() -> None:
    index = [_entry('a', 'READY'), _entry('b', 'READY'), UNLOADED]
    assert mr.models_unloaded(index, ['a', 'pe_crop_encoder']) == ['pe_crop_encoder']


@pytest.fixture
def _split_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_REQUIRED_MODELS', 'a,b,c')
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe', raising=False)


@pytest.mark.usefixtures('_split_env')
def test_the_on_demand_models_are_the_required_ones_the_preload_list_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a,pe_image_encoder')
    required = mr.required_model_names()
    assert mr.on_demand_model_names(required) == [
        n for n in required if n not in ('a', 'pe_image_encoder')
    ]
    assert 'a' not in mr.on_demand_model_names(required)


@pytest.mark.usefixtures('_split_env')
@pytest.mark.parametrize(
    ('on_demand', 'preload'),
    [('false', 'a'), ('', 'a'), ('true', ''), ('true', None)],
)
def test_nothing_is_on_demand_unless_the_switch_is_on_and_the_preload_list_is_known(
    monkeypatch: pytest.MonkeyPatch, on_demand: str, preload: str | None
) -> None:
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', on_demand)
    if preload is None:
        monkeypatch.delenv('OP_MODEL_PRELOAD', raising=False)
    else:
        monkeypatch.setenv('OP_MODEL_PRELOAD', preload)
    assert mr.on_demand_model_names(mr.required_model_names()) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures('_split_env')
async def test_ready_stays_green_while_an_on_demand_model_is_unloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An idle unload must not turn /ready red: only the preloaded models have to be READY."""
    from src.routers import health
    from src.services.models import model_control

    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a,b,pe_image_encoder')
    required = mr.required_model_names()
    asked: list[str] = []

    async def index(_self: object) -> list[dict[str, str]]:
        return [
            _entry(n, 'UNAVAILABLE', 'unloaded') if n == 'pe_crop_encoder' else _entry(n, 'READY')
            for n in required
        ]

    async def config(_self: object, name: str) -> dict[str, object]:
        asked.append(name)
        return _config(['3', '224', '224'])

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    ok, detail, bad = await health._probe_required_models()
    assert (ok, bad) == (True, [])
    assert 'pe_crop_encoder' in detail
    assert 'pe_crop_encoder' not in asked, 'an unloaded model has no configuration to read'


@pytest.mark.asyncio
@pytest.mark.usefixtures('_split_env')
async def test_ready_is_red_when_an_on_demand_model_is_not_in_the_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health
    from src.services.models import model_control

    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a,b')

    async def index(_self: object) -> list[dict[str, str]]:
        return [_entry(n, 'READY') for n in mr.required_model_names() if n != 'c']

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    ok, _detail, bad = await health._probe_required_models()
    assert ok is False
    assert [(b['name'], b['state']) for b in bad] == [('c', 'MISSING')]


FACE_MODELS = {
    'scrfd_10g_bnkps',
    'arcface_w600k_r50',
    'scrfd_10g_bnkps_uint8',
    'arcface_w600k_r50_uint8',
}


def test_faces_off_drops_the_face_models_from_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    required = mr.required_model_names()
    assert not FACE_MODELS & set(required)
    assert 'yolo26_small_trt' in required


def test_faces_off_drops_the_face_models_from_an_explicit_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    monkeypatch.setenv(
        'OP_REQUIRED_MODELS',
        'yolov11_small_trt_end2end,scrfd_10g_bnkps,arcface_w600k_r50,'
        'scrfd_10g_bnkps_uint8,arcface_w600k_r50_uint8',
    )
    assert mr.required_model_names() == ['yolov11_small_trt_end2end', *mr.active_core_models()]


# ---- the crop encoder's built size is checked against the configured one ----


def _config(dims: list[object], name: str = 'images') -> dict[str, object]:
    """``GET /v2/models/<m>/config``: protobuf JSON, so int64 dims arrive as strings."""
    return {
        'name': 'pe_crop_encoder',
        'max_batch_size': 32,
        'input': [{'name': name, 'dims': dims}],
    }


def test_a_crop_engine_built_at_the_configured_size_passes() -> None:
    assert mr.crop_input_problem(_config(['3', '224', '224']), 'pe_crop_encoder', 224) is None
    assert mr.crop_input_problem(_config([3, 224, 224]), 'pe_crop_encoder', 224) is None


def test_a_crop_engine_built_at_another_size_is_named_with_both_sizes() -> None:
    why = mr.crop_input_problem(_config(['3', '336', '336']), 'pe_crop_encoder', 224)
    assert why is not None
    for part in ('pe_crop_encoder', '336', '224', 'PE_CROP_SIZE'):
        assert part in why


def test_the_rebuild_hint_is_a_command_that_exists() -> None:
    why = mr.crop_input_problem(_config(['3', '336', '336']), 'pe_crop_encoder', 224)
    assert why is not None
    assert './openprocessor models install --only pe' in why
    assert 'make pe-build-crop-trt' not in why


@pytest.mark.parametrize(
    'config',
    [None, {}, {'input': []}, _config(['3', '224', '224'], name='pixels'), _config(['3', '224'])],
)
def test_a_config_that_cannot_be_read_is_a_problem_not_a_pass(config: object) -> None:
    assert mr.crop_input_problem(fake_as(dict, config), 'pe_crop_encoder', 224) is not None


@pytest.mark.asyncio
async def test_readiness_refuses_a_crop_engine_of_the_wrong_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health
    from src.services.models import model_control

    monkeypatch.setenv('OP_REQUIRED_MODELS', 'pe_crop_encoder')

    async def index(_self: object) -> list[dict[str, str]]:
        return [_entry(n, 'READY') for n in ('pe_crop_encoder', *mr.active_core_models())]

    async def config(_self: object, _name: str) -> dict[str, object]:
        return _config(['3', '336', '336'])

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    ok, detail, bad = await health._probe_required_models()
    assert ok is False
    assert 'PE_CROP_SIZE' in detail
    assert bad[0]['name'] == 'pe_crop_encoder'


@pytest.mark.asyncio
async def test_readiness_passes_a_crop_engine_of_the_configured_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health
    from src.services.models import model_control

    monkeypatch.setenv('OP_REQUIRED_MODELS', 'pe_crop_encoder')

    async def index(_self: object) -> list[dict[str, str]]:
        return [_entry(n, 'READY') for n in ('pe_crop_encoder', *mr.active_core_models())]

    async def config(_self: object, _name: str) -> dict[str, object]:
        return _config(['3', '224', '224'])

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    assert (await health._probe_required_models())[0] is True


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['LOADING', 'UNAVAILABLE', 'UNLOADING'])
async def test_ready_waits_for_the_served_encoders_image_and_text_engines(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """An install serving MobileCLIP is not ready while either of its engines is not READY, even
    when every other required model is (the install start waits on this answer)."""
    from src.routers import health
    from src.services.models import model_control

    monkeypatch.delenv('OP_REQUIRED_MODELS', raising=False)
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip', raising=False)
    served = ('mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder')

    for loading in served:

        async def index(_self: object, loading: str = loading) -> list[dict[str, str]]:
            return [
                _entry(n, state if n == loading else 'READY') for n in mr.required_model_names()
            ]

        monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
        ok, detail, bad = await health._probe_required_models()
        assert ok is False
        assert [b['name'] for b in bad] == [loading]
        assert loading in detail


# ---- the MobileCLIP image model must take UINT8 ----


def _image_config(data_type: str, name: str = 'images') -> dict[str, object]:
    return {'input': [{'name': name, 'data_type': data_type, 'dims': ['3', '256', '256']}]}


def test_a_uint8_mobileclip_build_passes() -> None:
    config = _image_config('TYPE_UINT8')
    assert mr.encoder_input_problem(fake_as(dict, config), 'mobileclip2_s2_image_encoder') is None


def test_an_fp32_mobileclip_build_is_named_with_the_rebuild_command() -> None:
    why = mr.encoder_input_problem(_image_config('TYPE_FP32'), 'mobileclip2_s2_image_encoder')
    assert why is not None
    assert 'mobileclip2_s2_image_encoder' in why
    assert 'TYPE_FP32' in why
    assert './openprocessor models install --only mobileclip' in why
    assert 'make export' not in why


@pytest.mark.parametrize('config', [None, {}, {'input': []}, _image_config('TYPE_UINT8', 'pixels')])
def test_a_config_without_an_images_input_is_a_problem(config: object) -> None:
    assert (
        mr.encoder_input_problem(fake_as(dict, config), 'mobileclip2_s2_image_encoder') is not None
    )


# ---- the OCR models must take UINT8 ----


def _ocr_config(data_type: str, name: str = 'x') -> dict[str, object]:
    return {'input': [{'name': name, 'data_type': data_type, 'dims': ['3', '-1', '-1']}]}


def test_a_uint8_ocr_build_passes() -> None:
    assert mr.ocr_input_problem(_ocr_config('TYPE_UINT8'), 'paddleocr_rec_trt_uint8') is None


def test_an_fp32_ocr_build_is_named_with_its_input_type() -> None:
    why = mr.ocr_input_problem(_ocr_config('TYPE_FP32'), 'paddleocr_rec_trt_uint8')
    assert why is not None
    assert 'paddleocr_rec_trt_uint8' in why
    assert 'TYPE_FP32' in why
    assert 'TYPE_UINT8' in why
    assert './openprocessor models install --only ocr' in why
    assert 'make export' not in why


@pytest.mark.parametrize('config', [None, {}, {'input': []}, _ocr_config('TYPE_UINT8', 'pixels')])
def test_an_ocr_config_without_an_x_input_is_a_problem(config: object) -> None:
    assert mr.ocr_input_problem(fake_as(dict, config), 'paddleocr_det_trt_uint8') is not None


@pytest.mark.asyncio
async def test_readiness_refuses_an_ocr_model_with_a_float_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health
    from src.services.models import model_control

    monkeypatch.setenv('OP_REQUIRED_MODELS', 'paddleocr_rec_trt_uint8')

    async def index(_self: object) -> list[dict[str, str]]:
        return [_entry(n, 'READY') for n in ('paddleocr_rec_trt_uint8', *mr.active_core_models())]

    async def config(_self: object, name: str) -> dict[str, object]:
        return (
            _config(['3', '224', '224']) if name == 'pe_crop_encoder' else _ocr_config('TYPE_FP32')
        )

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    ok, detail, bad = await health._probe_required_models()
    assert ok is False
    assert 'paddleocr_rec_trt_uint8' in detail
    assert bad[0]['state'] == 'MISCONFIGURED'


MOBILECLIP = ('mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder')


@pytest.fixture
def _both_built_pe_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--encoder both`` with PE serving: the installer requires both families, Triton preloads PE only."""
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe', raising=False)
    monkeypatch.setenv(
        'OP_REQUIRED_MODELS', f'pe_image_encoder,pe_crop_encoder,{",".join(MOBILECLIP)}'
    )
    monkeypatch.delenv('OP_MODEL_ON_DEMAND', raising=False)
    monkeypatch.delenv('OP_MODEL_PRELOAD', raising=False)


@pytest.mark.usefixtures('_both_built_pe_core')
def test_the_inactive_family_passes_when_unloaded_whatever_the_switch_says() -> None:
    required = mr.required_model_names()
    index = [
        _entry('pe_image_encoder', 'READY'),
        _entry('pe_crop_encoder', 'READY'),
        *(_entry(n, 'UNAVAILABLE', 'unloaded') for n in MOBILECLIP),
    ]
    assert mr.unloaded_ok_model_names(required) == list(MOBILECLIP)
    assert mr.models_not_ready(index, required, [], mr.unloaded_ok_model_names(required)) == []
    assert mr.unserved_models(index, required) == ([], list(MOBILECLIP))


@pytest.mark.usefixtures('_both_built_pe_core')
def test_a_model_triton_never_loaded_passes_as_the_inactive_family() -> None:
    """After a Triton start that preloads PE only, the index lists the MobileCLIP models by name alone:
    no version, no state, no reason (the live op-combined stack answered 503 for exactly this shape)."""
    required = mr.required_model_names()
    index = [
        _entry('pe_image_encoder', 'READY'),
        _entry('pe_crop_encoder', 'READY'),
        *({'name': n} for n in MOBILECLIP),
    ]
    assert mr.unserved_models(index, required) == ([], list(MOBILECLIP))


@pytest.mark.usefixtures('_both_built_pe_core')
def test_a_never_loaded_model_does_not_excuse_the_active_family() -> None:
    required = mr.required_model_names()
    index = [
        {'name': 'pe_image_encoder'},
        _entry('pe_crop_encoder', 'READY'),
        *(_entry(n, 'READY') for n in MOBILECLIP),
    ]
    bad, _unloaded = mr.unserved_models(index, required)
    assert [b['name'] for b in bad] == ['pe_image_encoder']


@pytest.mark.usefixtures('_both_built_pe_core')
def test_the_active_family_is_never_excused_for_being_unloaded() -> None:
    required = mr.required_model_names()
    index = [
        _entry('pe_image_encoder', 'UNAVAILABLE', 'unloaded'),
        _entry('pe_crop_encoder', 'READY'),
        *(_entry(n, 'READY') for n in MOBILECLIP),
    ]
    bad, unloaded = mr.unserved_models(index, required)
    assert [b['name'] for b in bad] == ['pe_image_encoder']
    assert unloaded == []


@pytest.mark.usefixtures('_both_built_pe_core')
@pytest.mark.parametrize(
    ('state', 'reason'),
    [('LOADING', ''), ('UNLOADING', ''), ('UNAVAILABLE', 'failed to load: no plan')],
)
def test_the_inactive_family_keeps_loading_and_failing_models_not_ready(
    state: str, reason: str
) -> None:
    """A model on its way up is waited for ("models still loading"), a broken one is refused."""
    required = mr.required_model_names()
    index = [
        _entry('pe_image_encoder', 'READY'),
        _entry('pe_crop_encoder', 'READY'),
        _entry(MOBILECLIP[0], 'READY'),
        _entry(MOBILECLIP[1], state, reason),
    ]
    bad, _unloaded = mr.unserved_models(index, required)
    assert [b['name'] for b in bad] == [MOBILECLIP[1]]


@pytest.mark.usefixtures('_both_built_pe_core')
def test_an_inactive_model_that_is_not_in_the_repository_is_refused_cleanly() -> None:
    """Never built: Triton does not list it, so it is MISSING, not something to wait for or to load."""
    required = mr.required_model_names()
    index = [_entry('pe_image_encoder', 'READY'), _entry('pe_crop_encoder', 'READY')]
    bad, unloaded = mr.unserved_models(index, required)
    assert {b['name']: b['state'] for b in bad} == dict.fromkeys(MOBILECLIP, 'MISSING')
    assert unloaded == []


@pytest.mark.asyncio
@pytest.mark.usefixtures('_both_built_pe_core')
async def test_ready_stays_green_while_the_inactive_family_is_unloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health
    from src.services.models import model_control

    required = mr.required_model_names()
    asked: list[str] = []

    async def index(_self: object) -> list[dict[str, str]]:
        return [
            _entry(n, 'UNAVAILABLE', 'unloaded') if n in MOBILECLIP else _entry(n, 'READY')
            for n in required
        ]

    async def config(_self: object, name: str) -> dict[str, object]:
        asked.append(name)
        return _config(['3', '224', '224'])

    monkeypatch.setattr(model_control.ModelControlService, 'get_repository_index', index)
    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    ok, detail, bad = await health._probe_required_models()
    assert (ok, bad) == (True, [])
    assert MOBILECLIP[0] in detail
    assert not set(MOBILECLIP) & set(asked), 'an unloaded model has no configuration to read'
