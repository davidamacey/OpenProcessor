"""Engine build stamps for the yolo, mobileclip, faces and ocr groups (#415).

Same contract as the PE group (test_model_setup.py): a build records a stamp
per engine, and a stamp that no longer matches the host or the ONNX makes the
group rebuild instead of being skipped as up to date.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest
from test_model_setup import LIB, STAMP_STUBS


if TYPE_CHECKING:
    from pathlib import Path


# group -> {engine model: (ONNX under OP_DIR, precision the build is designed for)}
ENGINES: dict[str, dict[str, tuple[str, str]]] = {
    'yolo': {
        'yolov11_small_trt_end2end': ('models/yolov11_small_end2end/1/model.onnx', 'fp16'),
    },
    'mobileclip': {
        'mobileclip2_s2_image_encoder': (
            'pytorch_models/mobileclip2_s2_image_encoder.onnx',
            'fp16',
        ),
        'mobileclip2_s2_text_encoder': ('pytorch_models/mobileclip2_s2_text_encoder.onnx', 'fp32'),
    },
    'faces': {
        'scrfd_10g_bnkps': ('pytorch_models/scrfd_10g_bnkps.onnx', 'fp16'),
        'arcface_w600k_r50': ('pytorch_models/arcface_w600k_r50.onnx', 'fp16'),
        'scrfd_10g_bnkps_uint8': ('pytorch_models/scrfd_10g_bnkps.onnx', 'fp16'),
        'arcface_w600k_r50_uint8': ('pytorch_models/arcface_w600k_r50.onnx', 'fp16'),
    },
    'ocr': {
        'paddleocr_det_trt_uint8': ('pytorch_models/paddleocr/ppocrv6_det_medium.onnx', 'fp32'),
        'paddleocr_rec_trt_uint8': ('pytorch_models/paddleocr/ppocrv6_rec_medium.onnx', 'fp32'),
    },
}
GROUP_MODELS = {
    'yolo': ['yolov11_small_trt_end2end'],
    'mobileclip': ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'],
    'faces': [
        'scrfd_10g_bnkps',
        'arcface_w600k_r50',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
    ],
    'ocr': [
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
    ],
}
PLANS = {
    'yolo': ['yolov11_small_trt_end2end'],
    'mobileclip': ['mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'],
    'faces': [
        'scrfd_10g_bnkps',
        'arcface_w600k_r50',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
    ],
    'ocr': [
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
    ],
}
GROUPS = list(ENGINES)
# Groups whose unstamped engines can be adopted: an engine of a model with a recipe (the
# detector, the OCR pair) cannot, no recipe or pin is provable from an engine with no stamp.
ADOPTABLE = [g for g in GROUPS if g not in ('yolo', 'ocr')]
YOLO = 'yolov11_small_trt_end2end'
# The detector engine is built by the fused export recipe (B3); its stamp must say so.
RECIPE = 'recipe=fused-v1'
OCR_RECIPE = 'recipe=ppocrv6-medium-v1'
OCR_DET = 'paddleocr_det_trt_uint8'
OCR_REC = 'paddleocr_rec_trt_uint8'


def _onnx_bytes(model: str) -> bytes:
    # a uint8 build is made from the same ONNX as its FP32 model
    return f'onnx-of-{model.removesuffix("_uint8")}'.encode()


def _sha(model: str) -> str:
    return hashlib.sha256(_onnx_bytes(model)).hexdigest()


def _put_onnx(tmp_path: Path, group: str) -> None:
    for model, (rel, _) in ENGINES[group].items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_onnx_bytes(model))


def _onnx_rel(model: str) -> str:
    return next(
        rel for engines in ENGINES.values() for m, (rel, _) in engines.items() if m == model
    )


def _row(
    model: str, precision: str, *, cc: str = '8.6', sha: str | None = None, onnx: str | None = None
) -> str:
    ws = 8 if model == OCR_REC else 4
    flags = f'trt-python-api target=default workspace={ws}G'
    if model == YOLO:
        flags += f' {RECIPE}'
    if model in (OCR_DET, OCR_REC):
        flags += f' {OCR_RECIPE}'
    flags += f' onnx={onnx or _onnx_rel(model)}'
    return f'{model}\t{precision}\t\tv110100\t{cc}\t{sha or _sha(model)}\t{flags}\n'


def _good_stamps(group: str) -> dict[str, str]:
    return {m: _row(m, prec) for m, (_, prec) in ENGINES[group].items()}


def _installed(tmp_path: Path, group: str, stamps: dict[str, str]) -> str:
    """An installed, READY, up-to-date-looking group; returns the bash prelude."""
    for model in PLANS[group]:
        plan = tmp_path / 'models' / model / '1' / 'model.plan'
        plan.parent.mkdir(parents=True, exist_ok=True)
        plan.write_text('x')
    (tmp_path / '.install').mkdir(exist_ok=True)
    (tmp_path / '.install' / 'groups.tsv').write_text(f'{group}\tok\t5\n')
    (tmp_path / '.install' / 'precision.tsv').write_text(''.join(stamps.values()))
    _put_onnx(tmp_path, group)
    return (
        f'source {LIB}; OP_DIR="{tmp_path}"; {STAMP_STUBS}'
        'triton_model_ready() { return 0; }; triton_load_and_wait() { return 0; }; '
        'dc() { return 0; }; '
    )


@pytest.mark.parametrize('group', GROUPS)
def test_build_records_a_full_stamp_for_every_engine(tmp_path: Path, bash, group: str) -> None:
    _put_onnx(tmp_path, group)
    (tmp_path / '.install').mkdir()
    out = bash(
        f'source {LIB}; OP_DIR="{tmp_path}"; sleep() {{ :; }}; {STAMP_STUBS} '
        'triton_load_and_wait() { return 0; }; dc() { return 0; }; '
        f'model_setup_run_group {group}; echo "rc=$?"'
    )
    assert 'rc=0' in out.stdout
    rows = {
        r[0]: r
        for r in (
            line.split('\t')
            for line in (tmp_path / '.install' / 'precision.tsv').read_text().splitlines()
        )
    }
    assert set(rows) == set(ENGINES[group])
    for model, (_, precision) in ENGINES[group].items():
        assert rows[model][1] == precision
        assert rows[model][3:6] == ['v110100', '8.6', _sha(model)]
        assert rows[model][6]
        assert (RECIPE in rows[model][6]) == (model == YOLO)
        assert (OCR_RECIPE in rows[model][6]) == (model in (OCR_DET, OCR_REC))
        assert rows[model][6].endswith(f' onnx={ENGINES[group][model][0]}')


@pytest.mark.parametrize('group', GROUPS)
def test_a_matching_stamp_lets_the_group_skip(tmp_path: Path, bash, group: str) -> None:
    prelude = _installed(tmp_path, group, _good_stamps(group))
    assert 'up to date, skipped' in bash(prelude + f'model_setup_run_group {group}').stdout


def _mismatches(group: str) -> dict[str, dict[str, str]]:
    first = next(iter(ENGINES[group]))
    last = list(ENGINES[group])[-1]
    other_sha = {**_good_stamps(group), first: _row(first, ENGINES[group][first][1], sha='0' * 64)}
    other_arch = {**_good_stamps(group), last: _row(last, ENGINES[group][last][1], cc='7.5')}
    fallback = {**_good_stamps(group), first: _row(first, 'fp32_fallback')}
    return {
        'ONNX changed': other_sha,
        'compute capability 7.5': other_arch,
        'built as fp32_fallback': fallback,
    }


@pytest.mark.parametrize('group', GROUPS)
def test_a_stale_or_missing_stamp_forces_a_rebuild(tmp_path: Path, bash, group: str) -> None:
    for reason, stamps in _mismatches(group).items():
        prelude = _installed(tmp_path, group, stamps)
        out = bash(prelude + f'model_setup_run_group {group}').stdout
        assert 'skipped' not in out, reason
        assert 'engine stamp is stale' in out, reason
        assert reason in out, reason


def test_precision_report_lists_only_recorded_fallbacks(tmp_path: Path, bash) -> None:
    stamps = {
        'mobileclip2_s2_text_encoder': _row('mobileclip2_s2_text_encoder', 'fp32'),
        'scrfd_10g_bnkps': _row('scrfd_10g_bnkps', 'fp32_fallback'),
    }
    (tmp_path / '.install').mkdir()
    (tmp_path / '.install' / 'precision.tsv').write_text(''.join(stamps.values()))
    out = bash(f'source {LIB}; OP_DIR="{tmp_path}" model_setup_precision_report').stdout
    assert out.strip() == 'scrfd_10g_bnkps\tfp32_fallback'


# Engines built before per-engine stamps (v0.6.0 stamped only pe_image_encoder).
PE_ROW = 'pe_image_encoder\tfp16\t\tv110100\t8.6\t' + 'a' * 64 + '\tflags\n'


def _unstamped(tmp_path: Path, group: str, *, pe_row: str | None = PE_ROW) -> str:
    """An installed group whose engines have no ledger rows, only (optionally) the PE row."""
    prelude = _installed(tmp_path, group, {})
    for model in ENGINES[group]:
        cfg = tmp_path / 'models' / model / 'config.pbtxt'
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text('input [\n  {\n    name: "x"\n    data_type: TYPE_FP32\n  }\n]\n')
    if pe_row is not None:
        (tmp_path / '.install' / 'precision.tsv').write_text(pe_row)
    # Any docker compose call is a rebuild step: leave a marker.
    return prelude + 'dc() { touch "$OP_DIR/rebuilt"; return 0; }; '


def _rows(tmp_path: Path) -> dict[str, list[str]]:
    text = (tmp_path / '.install' / 'precision.tsv').read_text()
    return {r[0]: r for r in (line.split('\t') for line in text.splitlines())}


@pytest.mark.parametrize('with_pe_row', [True, False])
@pytest.mark.parametrize('group', ADOPTABLE)
def test_a_valid_unstamped_engine_is_adopted_not_rebuilt(
    tmp_path: Path, bash, group: str, with_pe_row: bool
) -> None:
    prelude = _unstamped(tmp_path, group, pe_row=PE_ROW if with_pe_row else None)
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in out
    assert not (tmp_path / 'rebuilt').exists()
    rows = _rows(tmp_path)
    for model, (_, precision) in ENGINES[group].items():
        assert rows[model][1] == precision
        assert rows[model][2].startswith('adopted: built before per-engine stamps')
        assert rows[model][3:6] == ['v110100', '8.6', _sha(model)]
    if with_pe_row:
        assert rows['pe_image_encoder'][5] == 'a' * 64  # the reference row is untouched
    # once adopted the engine is an ordinary stamped one
    again = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in again


def test_an_unstamped_detector_engine_is_never_adopted(tmp_path: Path, bash) -> None:
    """Nothing proves which recipe built an engine that has no stamp (before B3 it was the
    EfficientNMS export), so the detector group rebuilds instead of adopting it."""
    prelude = _unstamped(tmp_path, 'yolo')
    cfg = tmp_path / 'models' / YOLO / 'config.pbtxt'
    cfg.write_text('input [\n  {\n    name: "images"\n    data_type: TYPE_UINT8\n  }\n]\n')
    out = bash(prelude + 'model_setup_run_group yolo').stdout
    assert 'skipped' not in out
    assert 'engine stamp is stale (no build stamp' in out
    assert (tmp_path / 'rebuilt').exists()


def test_a_0_6_0_detector_stamp_is_stale_and_the_group_exports_again(tmp_path: Path, bash) -> None:
    """An upgrade keeps the old ONNX, so its hash still matches: only the recipe token can make
    the stamp of an engine built by the EfficientNMS export stale, and the rebuild is the whole
    group (a re-export), not a plan built from the old ONNX."""
    old = (
        f'{YOLO}\tfp16\t\tv110100\t8.6\t{_sha(YOLO)}\ttrt-python-api target=default workspace=4G\n'
    )
    prelude = _installed(tmp_path, 'yolo', {YOLO: old}) + (
        'dc() { echo "$*" >> "$OP_DIR/dc.log"; return 0; }; '
    )
    out = bash(prelude + 'model_setup_run_group yolo').stdout
    assert 'skipped' not in out
    assert 'engine stamp is stale (exported by recipe none, now fused-v1' in out
    assert 'ultralytics_export.py' in (tmp_path / 'dc.log').read_text()
    assert RECIPE in _rows(tmp_path)[YOLO][6]


def test_only_the_detector_stamp_carries_a_recipe(tmp_path: Path, bash) -> None:
    """Of the engines that are not the OCR pair (which has its own recipe, below)."""
    out = bash(
        f'source {LIB}; OP_DIR="{tmp_path}"; '
        f'for m in {YOLO} mobileclip2_s2_image_encoder scrfd_10g_bnkps; do '
        'echo "$m: $(_ms_build_flags $m)"; done'
    ).stdout
    lines = dict(line.split(': ', 1) for line in out.strip().splitlines())
    assert RECIPE in lines[YOLO]
    assert not [m for m, flags in lines.items() if m != YOLO and 'recipe=' in flags]


def test_the_ocr_pair_stamps_carry_the_medium_recipe(tmp_path: Path, bash) -> None:
    out = bash(
        f'source {LIB}; OP_DIR="{tmp_path}"; '
        f'for m in {OCR_DET} {OCR_REC}; do echo "$m: $(_ms_build_flags $m)"; done'
    ).stdout
    lines = dict(line.split(': ', 1) for line in out.strip().splitlines())
    assert all(OCR_RECIPE in flags for flags in lines.values())
    assert len(lines) == 2


def _unadoptable(tmp_path: Path, group: str, case: str) -> str:
    first = next(iter(ENGINES[group]))
    pe_row = PE_ROW
    extra = ''
    if case == 'tensorrt differs from the PE stamp':
        pe_row = PE_ROW.replace('v110100', 'v100000')
    elif case == 'compute capability differs from the PE stamp':
        pe_row = PE_ROW.replace('\t8.6\t', '\t7.5\t')
    elif case == 'not READY in Triton':
        extra = 'triton_model_ready() { return 1; }; triton_load_and_wait() { return 1; }; '
    elif case == 'no GPU compute capability':
        extra = '_ms_compute_cap() { :; }; '
    elif case == 'no TensorRT version':
        extra = '_ms_trt_version() { :; }; '
    prelude = _unstamped(tmp_path, group, pe_row=pe_row) + extra
    if case == 'engine missing':
        (tmp_path / 'models' / PLANS[group][0] / '1' / 'model.plan').unlink()
    elif case == 'no config input datatype':
        (tmp_path / 'models' / first / 'config.pbtxt').unlink()
    elif case == 'engine empty':
        (tmp_path / 'models' / PLANS[group][0] / '1' / 'model.plan').write_text('')
    return prelude


UNADOPTABLE = [
    'tensorrt differs from the PE stamp',
    'compute capability differs from the PE stamp',
    'not READY in Triton',
    'no GPU compute capability',
    'no TensorRT version',
    'engine missing',
    'engine empty',
    'no config input datatype',
]


@pytest.mark.parametrize('case', UNADOPTABLE)
@pytest.mark.parametrize('group', GROUPS)
def test_an_unstamped_engine_that_cannot_be_verified_is_rebuilt(
    tmp_path: Path, bash, group: str, case: str
) -> None:
    prelude = _unadoptable(tmp_path, group, case)
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'skipped' not in out, case
    assert 'engine stamp is stale (no build stamp' in out, case
    assert 'adopted' not in (tmp_path / '.install' / 'precision.tsv').read_text(), case
    assert (tmp_path / 'rebuilt').exists(), case


def test_a_missing_pe_stamp_is_never_adopted(tmp_path: Path, bash) -> None:
    prelude = (
        f'source {LIB}; OP_DIR="{tmp_path}"; {STAMP_STUBS}'
        'triton_model_ready() { return 0; }; triton_load_and_wait() { return 0; }; '
        'dc() { touch "$OP_DIR/rebuilt"; return 0; }; '
    )
    (tmp_path / '.install').mkdir()
    for rel in ('models/pe_image_encoder/1/model.plan', 'pytorch_models/pe_image_encoder.onnx'):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text('x')
    out = bash(prelude + 'model_setup_run_group pe').stdout
    assert 'engine stamp is stale (no build stamp' in out
    assert (tmp_path / 'rebuilt').exists()


def test_a_brace_style_config_input_is_adopted_not_rebuilt(tmp_path: Path, bash) -> None:
    # the shipped arcface config writes `input {` rather than `input [`
    prelude = _unstamped(tmp_path, 'faces')
    for model in ENGINES['faces']:
        cfg = tmp_path / 'models' / model / 'config.pbtxt'
        cfg.write_text(
            'input {\n  name: "input"\n  data_type: TYPE_FP32\n  dims: [3, 112, 112]\n}\n'
        )
    out = bash(prelude + 'model_setup_run_group faces').stdout
    assert 'up to date, skipped' in out
    assert not (tmp_path / 'rebuilt').exists()
    assert 'input=fp32' in _rows(tmp_path)['arcface_w600k_r50'][6]


@pytest.mark.parametrize('group', ['mobileclip', 'faces', 'ocr'])
def test_every_engine_of_a_group_is_stamped_when_docker_reads_stdin(
    tmp_path: Path, bash, group: str
) -> None:
    # `docker compose run` forwards stdin even with -T: the stamp loop must not lose its
    # remaining engines to the TensorRT version probe
    _put_onnx(tmp_path, group)
    (tmp_path / '.install').mkdir()
    out = bash(
        f'source {LIB}; OP_DIR="{tmp_path}"; _ms_compute_cap() {{ echo 8.6; }}; '
        'dc() { cat > /dev/null; echo 11.1.0.6; }; '
        f'_ms_record_group_stamps {group}; echo "rc=$?"'
    )
    assert 'rc=0' in out.stdout
    assert set(_rows(tmp_path)) == set(ENGINES[group])
    assert {row[3] for row in _rows(tmp_path).values()} == {'v110100'}


# ---- the TensorRT version of the stamp is read in the export image ----


def _trt_version(bash, tmp_path: Path, dc_body: str) -> tuple[str, str]:
    """(the arguments `dc` was called with, the stamp text) for a `dc` that runs ``dc_body``."""
    log = tmp_path / 'dc.log'
    out = bash(
        f'source {LIB}; dc() {{ echo "$*" >> "{log}"; {dc_body}; }}; '
        'echo "version:$(_ms_trt_version)"'
    ).stdout
    return (log.read_text() if log.exists() else ''), out.split('version:', 1)[1].strip()


def test_the_stamp_reads_tensorrt_from_the_export_image_not_triton(bash, tmp_path: Path) -> None:
    called, _ = _trt_version(bash, tmp_path, 'echo 11.5.0.63')
    assert 'model-export' in called
    assert 'tensorrt.__version__' in called
    assert 'triton-server' not in called
    assert 'trtexec' not in called


@pytest.mark.parametrize(
    ('wheel', 'stamp'),
    [
        ('11.5.0.63', 'v110500'),  # the pinned export image
        ('11.1.0.6', 'v110100'),  # the form the old trtexec banner gave: stamps stay equal
        ('10.13.3.9', 'v101303'),
        ('11.10.2', 'v111002'),
    ],
)
def test_the_stamp_is_v_and_six_digits_of_the_wheel_version(
    bash, tmp_path: Path, wheel: str, stamp: str
) -> None:
    assert _trt_version(bash, tmp_path, f'echo {wheel}')[1] == stamp


@pytest.mark.parametrize('body', ['echo; true', 'echo not-a-version', 'return 1'])
def test_an_unreadable_version_is_empty_so_the_stamp_is_refused(
    bash, tmp_path: Path, body: str
) -> None:
    assert _trt_version(bash, tmp_path, body)[1] == ''


@pytest.mark.parametrize(('wheel', 'adopted'), [('11.1.0.6', True), ('11.2.0.1', False)])
def test_a_pe_stamp_written_by_the_trtexec_banner_is_compared_with_the_wheel_version(
    bash, tmp_path: Path, wheel: str, adopted: bool
) -> None:
    """An unstamped engine is adopted only beside a PE stamp of the same TensorRT: the PE stamp
    of an install made before the builds moved (``v110100``) must equal the export image's."""
    prelude = _unstamped(tmp_path, 'faces')  # holds PE_ROW, a v110100 PE stamp
    model, (rel, precision) = next(iter(ENGINES['faces'].items()))
    out = bash(
        prelude.replace('_ms_trt_version() { echo v110100; }; ', '')
        + f'dc() {{ cat >/dev/null; echo {wheel}; }}; '
        f'_ms_adopt_unstamped {model} {rel} {precision} && echo ADOPTED || echo REFUSED'
    ).stdout
    assert ('ADOPTED' in out) is adopted, out


# ---- upgrade: stamps written before the build-target fields (#42) must not rebuild ----


def _old_format_stamps(group: str) -> dict[str, str]:
    return {
        m: f'{m}\t{prec}\t\tv110100\t8.6\t{_sha(m)}\ttrt-python-api {prec}'
        f'{f" {RECIPE}" if m == YOLO else ""}{f" {OCR_RECIPE}" if m in (OCR_DET, OCR_REC) else ""}\n'
        for m, (_, prec) in ENGINES[group].items()
    }


@pytest.mark.parametrize('group', GROUPS)
def test_old_format_stamps_under_the_default_target_skip_every_group(
    tmp_path: Path, bash, group: str
) -> None:
    prelude = _installed(tmp_path, group, _old_format_stamps(group)) + (
        'dc() { touch "$OP_DIR/rebuilt"; return 0; }; '
    )
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in out
    assert not (tmp_path / 'rebuilt').exists()


@pytest.mark.parametrize('group', GROUPS)
def test_old_format_stamps_rebuild_under_the_small_target(tmp_path: Path, bash, group: str) -> None:
    prelude = _installed(tmp_path, group, _old_format_stamps(group))
    out = bash(prelude + f'OP_TRT_BUILD_TARGET=small; model_setup_run_group {group}').stdout
    assert 'skipped' not in out
    assert 'built for target default, now small' in out


def test_a_group_already_built_small_is_kept_under_the_small_target(tmp_path: Path, bash) -> None:
    fresh = {
        m: f'{m}\t{prec}\t\tv110100\t8.6\t{_sha(m)}\ttrt-python-api {prec} target=small '
        f'workspace=2G {RECIPE}\n'
        for m, (_, prec) in ENGINES['yolo'].items()
    }
    prelude = _installed(tmp_path, 'yolo', fresh)
    out = bash(prelude + 'OP_TRT_BUILD_TARGET=small; model_setup_run_group yolo').stdout
    assert 'up to date, skipped' in out


def test_a_v060_ledger_keeps_every_engine_but_the_detector(tmp_path: Path, bash) -> None:
    """v0.6.0 stamped only the PE encoder (old flags); the other engines are adopted, none rebuilt.
    The detector is rebuilt: its 0.6.0 engine was built by the EfficientNMS export."""
    pe = (
        'pe_image_encoder\tfp16\t\tv110100\t8.6\t'
        + 'a' * 64
        + '\tmin1/opt8/max32 336x336 workspace8G strongly-typed input=uint8\n'
    )
    for group in ADOPTABLE:
        prelude = _unstamped(tmp_path, group, pe_row=pe)
        out = bash(prelude + f'model_setup_run_group {group}').stdout
        assert 'up to date, skipped' in out, group
    assert not (tmp_path / 'rebuilt').exists()
    assert _rows(tmp_path)['pe_image_encoder'][5] == 'a' * 64


# ---- engines already on disk are adopted, not rebuilt (#411 R2) ----


def _unloaded(tmp_path: Path, group: str, stamps: dict[str, str], *, loadable: bool) -> str:
    """An installed group whose engines are on disk but not loaded in Triton: a model is READY
    only after a load request, which succeeds only when `loadable`."""
    prelude = _installed(tmp_path, group, stamps)
    return (
        prelude
        + 'dc() { touch "$OP_DIR/rebuilt"; return 0; }; '
        + 'triton_model_ready() { [[ -e "$OP_DIR/loaded.$1" ]]; }; '
        + f'triton_load_and_wait() {{ {"touch" if loadable else "false"} "$OP_DIR/loaded.$1"; }}; '
    )


@pytest.mark.parametrize('group', GROUPS)
def test_engines_on_disk_but_not_loaded_are_loaded_not_rebuilt(
    tmp_path: Path, bash, group: str
) -> None:
    prelude = _unloaded(tmp_path, group, _good_stamps(group), loadable=True)
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in out
    assert not (tmp_path / 'rebuilt').exists()


@pytest.mark.parametrize('group', GROUPS)
def test_engines_triton_cannot_load_are_rebuilt_and_say_why(
    tmp_path: Path, bash, group: str
) -> None:
    prelude = _unloaded(tmp_path, group, _good_stamps(group), loadable=False)
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'skipped' not in out
    assert 'Triton could not load the existing' in out
    assert (tmp_path / 'rebuilt').exists()


@pytest.mark.parametrize('group', GROUPS)
def test_a_stamped_engine_whose_onnx_is_absent_is_kept(tmp_path: Path, bash, group: str) -> None:
    prelude = _installed(tmp_path, group, _good_stamps(group))
    for rel in {rel for rel, _ in ENGINES[group].values()}:  # the uint8 builds share the FP32 ONNX
        (tmp_path / rel).unlink()
    assert 'up to date, skipped' in bash(prelude + f'model_setup_run_group {group}').stdout


@pytest.mark.parametrize('group', ADOPTABLE)
def test_an_unstamped_engine_without_its_onnx_is_adopted(tmp_path: Path, bash, group: str) -> None:
    prelude = _unstamped(tmp_path, group)
    for rel in {rel for rel, _ in ENGINES[group].values()}:  # the uint8 builds share the FP32 ONNX
        (tmp_path / rel).unlink()
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in out
    assert not (tmp_path / 'rebuilt').exists()
    for model in ENGINES[group]:
        assert _rows(tmp_path)[model][5] == '-'
    # the ONNX appearing later is pinned (trust on first sight): no rebuild, the real hash is
    # recorded, so a later change of the ONNX is no longer masked by the "-" placeholder
    _put_onnx(tmp_path, group)
    assert 'up to date, skipped' in bash(prelude + f'model_setup_run_group {group}').stdout
    for model in ENGINES[group]:
        assert _rows(tmp_path)[model][5] == _sha(model)
    assert not (tmp_path / 'rebuilt').exists()


@pytest.mark.parametrize('group', ADOPTABLE)
def test_a_pinned_stamp_catches_a_later_onnx_change(tmp_path: Path, bash, group: str) -> None:
    prelude = _unstamped(tmp_path, group)
    onnx = {model: tmp_path / rel for model, (rel, _) in ENGINES[group].items()}
    for path in set(onnx.values()):
        path.unlink()
    bash(prelude + f'model_setup_run_group {group}')  # adopted with "-"
    _put_onnx(tmp_path, group)
    bash(prelude + f'model_setup_run_group {group}')  # pinned
    first = next(iter(onnx.values()))
    first.write_bytes(b'a different export')
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'ONNX changed since the build' in out
    assert (tmp_path / 'rebuilt').exists()


def test_an_unready_engine_keeps_the_placeholder_hash(tmp_path: Path, bash) -> None:
    # Only an engine Triton serves is pinned; the placeholder is never rewritten blind.
    prelude = _unstamped(tmp_path, 'mobileclip')
    model = next(iter(ENGINES['mobileclip']))
    (tmp_path / ENGINES['mobileclip'][model][0]).unlink()
    bash(prelude + 'model_setup_run_group mobileclip')
    _put_onnx(tmp_path, 'mobileclip')
    bash(prelude + 'triton_model_ready() { return 1; }; _ms_group_stamp_stale mobileclip')
    assert _rows(tmp_path)[model][5] == '-'


def _curl(rc: int, code: str) -> str:
    """A curl double: the /load POST exits RC and prints CODE; the pre-load state check (-w) says
    not loaded; anything else is not READY."""
    return (
        f'curl() {{ if [[ "$*" == */ready* && "$*" == *-w* ]]; then printf 400; return 0; fi; '
        f'if [[ "$*" == */load* ]]; then printf %s {code}; return {rc}; fi; return 22; }}; '
        'sleep() { :; }; '
    )


def test_strict_load_tells_triton_down_from_a_refused_load(bash) -> None:
    base = f'source {LIB}; log_warn() {{ :; }}; '
    down = bash(base + _curl(7, '000') + 'triton_load_and_wait m 4 strict; echo "rc=$?"')
    assert 'rc=2' in down.stdout  # unreachable: not "engine invalid"
    refused = bash(base + _curl(0, '400') + 'triton_load_and_wait m 4 strict; echo "rc=$?"')
    assert 'rc=1' in refused.stdout
    slow = bash(base + _curl(28, '000') + 'triton_load_and_wait m 4 strict; echo "rc=$?"')
    assert 'rc=1' in slow.stdout  # a load still running past curl's timeout is waited for


def test_a_slow_load_is_waited_for_not_called_unreachable(bash) -> None:
    script = (
        f'source {LIB}; log_warn() {{ :; }}; sleep() {{ :; }}; n=0; '
        'curl() { if [[ "$*" == */ready* && "$*" == *-w* ]]; then printf 400; return 0; fi; '
        'if [[ "$*" == */load* ]]; then printf 000; return 28; fi; '
        '(( ++n > 2 )) && return 0; return 22; }; '
        'triton_load_and_wait m 20 strict; echo "rc=$?"'
    )
    assert 'rc=0' in bash(script).stdout


@pytest.mark.parametrize('group', GROUPS)
def test_triton_down_fails_the_group_without_a_rebuild(tmp_path: Path, bash, group: str) -> None:
    prelude = _unloaded(tmp_path, group, _good_stamps(group), loadable=False)
    prelude += 'triton_load_and_wait() { return 2; }; '
    out = bash(prelude + f'model_setup_run_group {group}; echo "rc=$?"')
    assert 'rc=0' not in out.stdout
    assert 'rc=' in out.stdout
    assert 'not reachable' in out.stdout + out.stderr
    assert 'will be rebuilt' not in out.stdout
    assert not (tmp_path / 'rebuilt').exists()
    assert 'failed' in (tmp_path / '.install' / 'groups.tsv').read_text()


def test_a_failing_preload_stops_the_group_instead_of_rebuilding(tmp_path: Path, bash) -> None:
    prelude = _installed(tmp_path, 'yolo', _good_stamps('yolo'))
    prelude += '_ms_load_present_engines() { return 1; }; dc() { touch "$OP_DIR/rebuilt"; }; '
    out = bash('set -e; ' + prelude + 'model_setup_run_group yolo; echo "rc=$?"')
    assert 'rc=0' not in out.stdout
    assert not (tmp_path / 'rebuilt').exists()


# ---- the stamp, not the Triton image, decides whether an engine is rebuilt ----


@pytest.mark.parametrize('group', GROUPS)
def test_a_new_triton_image_does_not_rebuild_engines_with_a_matching_stamp(
    tmp_path: Path, bash, group: str
) -> None:
    """Every upgrade brings a new Triton image digest; the engines (about 27 minutes of builds) are
    rebuilt only when what they were built from changed: the ONNX, TensorRT, the GPU architecture or the
    build flags, which the stamp holds."""
    # state.json holds the digest of the Triton image of the last install; the upgrade brings another
    (tmp_path / '.install').mkdir(exist_ok=True)
    (tmp_path / '.install' / 'state.json').write_text('{"triton_image_digest": "sha256:old"}')
    prelude = (
        _installed(tmp_path, group, _good_stamps(group)) + 'MODEL_SETUP_TRITON_DIGEST=sha256:new; '
    )
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in out


@pytest.mark.parametrize('group', GROUPS)
def test_another_tensorrt_version_rebuilds_the_group(tmp_path: Path, bash, group: str) -> None:
    prelude = (
        _installed(tmp_path, group, _good_stamps(group)) + '_ms_trt_version() { echo v120000; }; '
    )
    out = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'skipped' not in out
    assert 'built with TensorRT v110100, now v120000' in out


@pytest.mark.parametrize('group', GROUPS)
def test_a_stamp_without_a_tensorrt_version_rebuilds_the_group(
    tmp_path: Path, bash, group: str
) -> None:
    stamps = {m: row.replace('\tv110100\t', '\t\t', 1) for m, row in _good_stamps(group).items()}
    out = bash(_installed(tmp_path, group, stamps) + f'model_setup_run_group {group}').stdout
    assert 'skipped' not in out
    assert 'stamp has no TensorRT version' in out


def test_an_unreadable_tensorrt_version_does_not_force_a_rebuild(tmp_path: Path, bash) -> None:
    """With the export image not answering there is nothing to compare; the engines are READY."""
    prelude = _installed(tmp_path, 'ocr', _good_stamps('ocr')) + '_ms_trt_version() { :; }; '
    assert 'up to date, skipped' in bash(prelude + 'model_setup_run_group ocr').stdout


@pytest.mark.parametrize('group', GROUPS)
def test_an_old_stamp_without_the_onnx_hash_rebuilds_once_then_carries_it(
    tmp_path: Path, bash, group: str
) -> None:
    old = {m: row.replace(_sha(m), '') for m, row in _good_stamps(group).items()}
    prelude = _installed(tmp_path, group, old)
    first = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'stamp has no ONNX hash' in first
    assert 'skipped' not in first
    assert {m: r[5] for m, r in _rows(tmp_path).items()} == {m: _sha(m) for m in ENGINES[group]}
    second = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'up to date, skipped' in second


@pytest.mark.parametrize('group', GROUPS)
def test_a_build_whose_onnx_is_not_on_the_host_still_carries_a_hash_field(
    tmp_path: Path, bash, group: str
) -> None:
    """The export runs in a container: when its ONNX is not under the install dir the stamp says so
    ("-", the adopted-engine placeholder) instead of an empty field, which every later run took for an old
    stamp and rebuilt, upgrade after upgrade."""
    (tmp_path / '.install').mkdir()
    prelude = (
        f'source {LIB}; OP_DIR="{tmp_path}"; sleep() {{ :; }}; {STAMP_STUBS} '
        'triton_model_ready() { return 0; }; triton_load_and_wait() { return 0; }; dc() { return 0; }; '
    )
    assert 'rc=0' in bash(prelude + f'model_setup_run_group {group}; echo "rc=$?"').stdout
    assert {r[5] for r in _rows(tmp_path).values()} == {'-'}
    again = bash(prelude + f'model_setup_run_group {group}').stdout
    assert 'stamp has no ONNX hash' not in again
