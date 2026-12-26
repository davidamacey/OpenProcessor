"""The real-weights tier (``scripts/native_parity/run_real.py``): the table names real writers and judges, a row's
verdict follows the writer and judge exit codes (never a skip), the OCR FP16 judge holds the measurement to the
``[auto]`` table, and the precision bars live in one file. CPU only, synthetic files, no card."""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET  # nosec B405  reads the JUnit file the module just wrote
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.native_parity import real_compare, run_real
from scripts.native_parity._common import save_npz


if TYPE_CHECKING:
    from collections.abc import Sequence


REPO = run_real.REPO_ROOT
CRATES = REPO / 'engine' / 'crates'
TABLE = run_real.load_table()
RUNNER_TEXT = run_real.RUNNER.read_text(encoding='utf-8')


def _runner_list(name: str) -> list[str]:
    body = re.search(rf'^{name}=\((.*?)^\)', RUNNER_TEXT, re.DOTALL | re.MULTILINE)
    assert body, name
    return body.group(1).split()


def _runner_packages() -> list[str]:
    match = re.search(r'^packages=\(([^)]*)\)', RUNNER_TEXT, re.MULTILINE)
    assert match
    return match.group(1).split()


# ---- the table -------------------------------------------------------------------------------------------------


def test_every_writer_of_the_runner_is_judged_by_a_row() -> None:
    """A writer nobody judges writes files nobody reads: that was the gap (plan 20, R-P1)."""
    judged = {row['writer'] for row in TABLE['model']}
    assert set(_runner_list('WRITERS')) == judged


def test_every_row_names_a_real_writer_test_that_is_ignored_with_the_writer_reason() -> None:
    for row in TABLE['model']:
        assert row['package'] in _runner_packages(), row['name']
        sources = '\n'.join(p.read_text() for p in (CRATES / row['package'] / 'tests').glob('*.rs'))
        found = re.search(
            rf'#\[ignore = "writer: judged by [^"]*"\]\s*\nfn {row["writer"]}\(\)', sources
        )
        assert found, f'{row["name"]}: no #[ignore = "writer: ..."] test fn {row["writer"]}'


def test_the_timing_prints_are_benches_not_tests() -> None:
    timing = ['timing_table', 'what_a_new_shape_costs', 'the_device_backend_call_time']
    timing += ['the_dense_conv_time_on_the_layers_of_the_networks']
    timing += [
        'the_track_kernels_time_on_the_shipped_shapes',
        'a_real_face_model_is_timed_per_session_variant',
    ]
    timing += ['the_device_time_of_the_ocr_networks_at_fp32_and_fp16']
    tests = '\n'.join(p.read_text() for p in CRATES.glob('*/tests/**/*.rs'))
    for name in timing:
        assert f'fn {name}' not in tests, name
    assert 'TIMING=' not in RUNNER_TEXT
    for crate in ('faces_rs', 'ppocr_rs', 'gpu_nn', 'gpu_track', 'vit_rs'):
        manifest = (CRATES / crate / 'Cargo.toml').read_text()
        assert '[[bench]]' in manifest, crate
        assert 'harness = false' in manifest, crate


def test_every_row_input_and_tool_is_known_and_placeholders_are_closed() -> None:
    known = {
        *run_real.HOST_INPUTS,
        'repo',
        'models',
        'sources',
        'model_dir',
        'inputs',
        'out',
        'ref',
    }
    known |= {'input_base', 'input_file'}
    text = run_real.TABLE.read_text(encoding='utf-8')
    for name in re.findall(r'\{([A-Za-z_][A-Za-z0-9_]*)\}', text):
        assert name in known or name in {'out_fp32', 'out_fp16'}, name


# ---- one precision bar in one place ------------------------------------------------------------------------


def test_the_embedding_cosine_bar_is_defined_once_in_the_bars_file() -> None:
    bars = run_real.tomllib.loads((REPO / 'engine/kernels/precision_bars.toml').read_text())
    assert bars['embedding']['cosine_min'] == 0.999
    pattern = re.compile(r'const\s+COSINE_(BAR|MIN)\s*:\s*f(32|64)\s*=\s*0\.99')
    for path in CRATES.glob('*/tests/**/*.rs'):
        text = path.read_text()
        assert not pattern.search(text.replace('0.99999', 'x')) or 'faces_rs/tests/common' in str(
            path
        ), path


def test_the_auto_table_keeps_exactly_the_two_ocr_networks_fp32() -> None:
    bars = run_real.tomllib.loads((REPO / 'engine/kernels/precision_bars.toml').read_text())
    off = {'tensorrt': 'fp32', 'rust': 'fp32'}
    assert bars['auto']['ocr_det'] == off
    assert bars['auto']['ocr_rec'] == off
    assert {k for k, v in bars['auto'].items() if v == 'fp16'} == {
        'pe',
        'mobileclip',
        'plate_reader',
    }


# ---- run_row: the verdict follows the exit codes ----------------------------------------------------------------


def _context(tmp_path: Path, runner: Any) -> run_real.Context:
    models = tmp_path / 'models'
    sources = tmp_path / 'sources'
    for name in ('plate_reader/1',):
        (models / name).mkdir(parents=True)
        (models / name / 'model.json').write_text('{}')
    sources.mkdir()
    (sources / 'cct_s_v2_global.onnx').write_bytes(b'x')
    host = {
        'OP_PARITY_MODELS': str(models),
        'OP_PARITY_SOURCES': str(sources),
        'OP_PARITY_PLATES': str(tmp_path / 'plates'),
    }
    work = tmp_path / 'work'
    return run_real.Context(
        work=work,
        gpu=1,
        env_file=tmp_path / 'inputs.env',
        archive=tmp_path / 'a.tar.zst',
        host=host,
        base_env=['OP_TRT_LIB_DIR=/libs'],
        run=runner,
    )


def _plate_row() -> dict[str, Any]:
    return next(r for r in TABLE['model'] if r['name'] == 'plate-reader')


class FakeSteps:
    """Stands in for the subprocess: makes the files each tool would make, answers with the chosen exit codes."""

    def __init__(self, writer: tuple[int, str] = (0, ''), judge: int = 0) -> None:
        self.writer, self.judge = writer, judge
        self.calls: list[list[str]] = []

    def __call__(self, command: Sequence[str], timeout_s: int) -> tuple[int, str]:
        self.calls.append(list(command))
        text = ' '.join(command)
        assert timeout_s > 0
        if 'real_inputs.py' in text:
            out = Path(command[command.index('--out') + 1])
            out.mkdir(parents=True, exist_ok=True)
            for name in ('cropped_plates.u8', 'cropped_plates.json'):
                (out / name).write_bytes(b'0')
            return 0, ''
        if 'real_oracle.py' in text:
            Path(command[command.index('--out') + 1]).write_bytes(b'ref')
            return 0, ''
        if run_real.RUNNER.name in text:
            return self.writer
        return self.judge, 'embed.cosine_min 0.5'


def test_a_row_passes_when_the_writer_ran_and_the_judge_exits_zero(tmp_path: Path) -> None:
    steps = FakeSteps()
    cases = run_real.run_row(_context(tmp_path, steps), TABLE, _plate_row())
    assert [(c.name, c.status) for c in cases] == [('plate-reader', 'pass')]
    runner = next(c for c in steps.calls if run_real.RUNNER.name in ' '.join(c))
    assert (
        runner[runner.index('--writer') + 1] == 'a_real_plate_reader_on_the_card_writes_its_logits'
    )
    assert runner[runner.index('--only') + 1] == 'vit_rs'
    env_file = Path(runner[runner.index('--env-file') + 1]).read_text()
    assert 'OP_TRT_LIB_DIR=/libs' in env_file
    assert '[vit_rs]' in env_file
    assert 'OP_REAL_OUT=' in env_file
    assert 'OP_REAL_MODEL_DIR=' in env_file


@pytest.mark.parametrize(('code', 'status'), [(1, 'fail'), (2, 'error'), (3, 'error')])
def test_a_judge_that_misses_a_bar_or_cannot_read_its_input_is_red_never_a_pass(
    tmp_path: Path, code: int, status: str
) -> None:
    cases = run_real.run_row(_context(tmp_path, FakeSteps(judge=code)), TABLE, _plate_row())
    assert [c.status for c in cases] == [status]


def test_a_writer_that_failed_on_a_missing_input_is_reported_as_not_run(tmp_path: Path) -> None:
    steps = FakeSteps(
        writer=(1, 'NOT RUN: missing input OP_REAL_MODEL_DIR: a converted model folder\n')
    )
    (case,) = run_real.run_row(_context(tmp_path, steps), TABLE, _plate_row())
    assert case.status == 'error'
    assert case.message.startswith('NOT RUN: missing input OP_REAL_MODEL_DIR')


def test_a_missing_source_model_fails_the_row_and_names_the_file(tmp_path: Path) -> None:
    ctx = _context(tmp_path, FakeSteps())
    (Path(ctx.host['OP_PARITY_SOURCES']) / 'cct_s_v2_global.onnx').unlink()
    (case,) = run_real.run_row(ctx, TABLE, _plate_row())
    assert case.status == 'fail'
    assert 'NOT RUN: missing input' in case.message
    assert 'cct_s_v2_global.onnx' in case.message


def test_an_unset_models_folder_is_named_not_a_relative_model_path(tmp_path: Path) -> None:
    """R1 printed `missing input yolo11s/1/model.json` for every row: the folder input was unset and the row's own
    relative path stood in for it."""
    ctx = _context(tmp_path, FakeSteps())
    del ctx.host['OP_PARITY_MODELS']
    (case,) = run_real.run_row(ctx, TABLE, _plate_row())
    assert case.status == 'fail'
    assert case.message.startswith('NOT RUN: missing input OP_PARITY_MODELS')


def test_the_inputs_file_may_carry_export_before_a_name(tmp_path: Path) -> None:
    """The file is the one a shell sources and the device runner accepts `export NAME=value`; the host inputs of the
    [native_parity] section must read the same lines (R1: every real-weights row was NOT RUN)."""
    env_file = tmp_path / 'inputs.env'
    env_file.write_text(
        'export OP_FP16_INPUTS=/fp16\nOP_TRT_LIB_DIR=/libs\n'
        '[native_parity]\nexport OP_PARITY_MODELS=/models\nOP_PARITY_SOURCES=/sources\n'
    )
    base, sections = run_real.parse_env_file(env_file)
    assert base == ['OP_FP16_INPUTS=/fp16', 'OP_TRT_LIB_DIR=/libs']
    assert run_real.host_inputs(sections) == {
        'OP_PARITY_MODELS': '/models',
        'OP_PARITY_SOURCES': '/sources',
    }


def test_an_unset_host_input_fails_the_row_and_names_it(tmp_path: Path) -> None:
    ctx = _context(tmp_path, FakeSteps())
    del ctx.host['OP_PARITY_PLATES']
    (case,) = run_real.run_row(ctx, TABLE, _plate_row())
    assert case.status == 'fail'
    assert 'missing input OP_PARITY_PLATES' in case.message


def test_a_row_with_two_judges_is_two_cases_and_the_junit_marks_each(tmp_path: Path) -> None:
    cases = [
        run_real.Case('ppocr-fp16-set::det', output='MEASURED MISS'),
        run_real.Case('ppocr-fp16-set::rec', 'fail', 'real_compare: a bar was missed (exit 1)'),
        run_real.Case('plate-reader', 'error', 'NOT RUN: missing input X: y'),
    ]
    path = tmp_path / 'out.xml'
    run_real.write_junit(cases, path)
    suite = ET.parse(path).getroot()
    assert suite.get('tests') == '3'
    assert suite.get('failures') == '1'
    assert suite.get('errors') == '1'
    kids = {c.get('name'): [k.tag for k in c] for c in suite}
    assert kids['ppocr-fp16-set::det'] == ['system-out']
    assert kids['ppocr-fp16-set::rec'] == ['failure', 'system-out']
    assert kids['plate-reader'] == ['error', 'system-out']
    assert 'MEASURED MISS' in next(iter(suite)).findtext('system-out', '')


def test_main_refuses_to_run_without_an_archive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        run_real.main(['--junit', str(tmp_path / 'j.xml'), '--archive', str(tmp_path / 'none')])
        == 2
    )
    assert 'needs --archive' in capsys.readouterr().err


def test_main_exit_status_is_red_when_any_case_is_red(tmp_path: Path) -> None:
    archive = tmp_path / 'a.tar.zst'
    archive.write_bytes(b'x')
    env_file = tmp_path / 'inputs.env'
    env_file.write_text(
        'OP_X=1\n[native_parity]\nOP_PARITY_MODELS=/nowhere\nOP_PARITY_SOURCES=/nowhere\n'
    )
    args = [
        '--archive',
        str(archive),
        '--junit',
        str(tmp_path / 'j.xml'),
        '--env-file',
        str(env_file),
    ]
    args += ['--work', str(tmp_path / 'w'), '--only', 'plate-reader']
    assert (
        run_real.main(args, run=FakeSteps()) == 1
    )  # the model folder is not there: NOT RUN is red
    assert ET.parse(tmp_path / 'j.xml').getroot().get('failures') == '1'


# ---- the judges ---------------------------------------------------------------------------------------------------


def _bars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, det: str, rec: str) -> None:
    """The bars file with the ``rust`` values of the two text networks set to ``det`` and ``rec``."""
    text = (REPO / 'engine/kernels/precision_bars.toml').read_text()
    for name, value in (('ocr_det', det), ('ocr_rec', rec)):
        line = f'{name} = {{ tensorrt = "fp32", rust = "{value}" }}'
        text, replaced = re.subn(rf'^{name} = .*$', line, text, flags=re.MULTILINE)
        assert replaced == 1, name
    path = tmp_path / 'bars.toml'
    path.write_text(text)
    monkeypatch.setattr(real_compare, 'PRECISION_BARS', path)


def _evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, network: str | None) -> None:
    """The evidence file with a full passing ``rust`` row set of ``network``, or with no row set."""
    base = json.loads(
        (CRATES / 'frame_engine/tests/golden/precision_evidence_cases.json').read_text()
    )['base']
    entries: list[dict[str, Any]] = []
    agreement: list[dict[str, Any]] = []
    if network:
        over = {'network': network, 'executor': 'rust'}
        metrics = {
            'ocr_det': ('det_line_hmean', 'det_word_hmean'),
            'ocr_rec': ('e2e_line_hmean', 'e2e_word_accuracy'),
        }[network]
        entry = base['entries'][0]
        entries = [
            entry | over | {'metric': metric, 'dataset': entry['dataset'] | {'name': set_id}}
            for metric in metrics
            for set_id in ('cocotext400', 'textocr400')
        ]
        agreement = [row | over for row in base['agreement']]
    path = tmp_path / 'precision_accuracy.json'
    path.write_text(json.dumps(base | {'entries': entries, 'agreement': agreement}))
    monkeypatch.setattr(real_compare, 'EVIDENCE', path)


def _check_set(tmp_path: Path, mask_flips: int, rec_flips: int) -> tuple[Path, Path]:
    """A one-file detector set (4 images of 16 x 16) and a recogniser set (10 lines of 6 steps)."""
    set_dir, out = tmp_path / 'set', tmp_path / 'out'
    set_dir.mkdir(parents=True)
    out.mkdir(parents=True)
    (set_dir / 'manifest.json').write_text(
        json.dumps(
            {
                'det': [{'file': 'd', 'h': 16, 'w': 16, 'n': 4}],
                'rec': [{'file': 'r', 'w': 24, 'n': 10}],
            }
        )
    )
    maps = np.zeros((4, 16, 16), dtype='<f4')
    maps[:, :8, :] = 0.9
    maps.tofile(out / 'det_16x16.fp32.f32')
    flipped = maps.copy()
    flipped[0, :mask_flips, 0] = 0.0  # pixels of image 0 that leave the mask
    flipped.tofile(out / 'det_16x16.fp16.f32')
    best = np.tile(np.array([0, 3, 3, 0, 5, 5], dtype='<i4'), (10, 1))
    changed = best.copy()
    changed[:rec_flips, 1] = 7
    for tag, rows in (('fp32', best), ('fp16', changed)):
        raw = rows.astype('<i4').tobytes() + np.zeros(rows.size, dtype='<f4').tobytes()
        (out / f'rec_24.{tag}.best').write_bytes(raw)
    return set_dir, out


@pytest.mark.parametrize(
    ('auto', 'flips', 'rows', 'exit_code', 'words'),
    [
        # misses the 0.95 IoU bar and auto serves FP32: the expected outcome
        ('fp32', 12, None, 0, 'MEASURED MISS'),
        # the native form meets the bar while auto keeps FP32
        ('fp32', 0, None, 0, 'NOTE'),
        # auto goes by the evidence: a missed agreement bar is reported, the rows decide
        ('evidence', 12, 'ocr_det', 0, 'MEASURED MISS'),
        ('evidence', 0, 'ocr_det', 0, 'meets the bar'),
        ('evidence', 12, None, 1, 'FAIL'),
        ('evidence', 0, None, 1, 'FAIL'),  # rows are needed whatever this run measures
        ('evidence', 0, 'ocr_rec', 1, 'FAIL'),  # another network's rows are not its own
    ],
)
def test_the_fp16_detector_judge_holds_the_auto_table_and_the_evidence_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    auto: str,
    flips: int,
    rows: str | None,
    exit_code: int,
    words: str,
) -> None:
    _bars(tmp_path, monkeypatch, det=auto, rec='fp32')
    _evidence(tmp_path, monkeypatch, rows)
    set_dir, out = _check_set(tmp_path, mask_flips=flips, rec_flips=10)
    code = real_compare.main(
        ['ocr_fp16', '--set', str(set_dir), '--out', str(out), '--network', 'det']
    )
    assert code == exit_code
    assert words in capsys.readouterr().out


def test_a_text_value_of_the_auto_table_outside_its_two_is_an_input_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bars(tmp_path, monkeypatch, det='fp16', rec='fp32')
    set_dir, out = _check_set(tmp_path, mask_flips=0, rec_flips=0)
    args = ['ocr_fp16', '--set', str(set_dir), '--out', str(out), '--network', 'det']
    assert real_compare.main(args) == 2


def test_the_fp16_recogniser_judge_counts_lines_read_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _bars(tmp_path, monkeypatch, det='fp32', rec='fp32')
    set_dir, out = _check_set(tmp_path, mask_flips=0, rec_flips=0)
    args = ['ocr_fp16', '--set', str(set_dir), '--out', str(out), '--network', 'rec']
    assert real_compare.main(args) == 0
    assert 'NOTE' in capsys.readouterr().out  # identical readings meet the 0.99 share
    set_dir, out = _check_set(tmp_path / 'two', mask_flips=0, rec_flips=1)
    args = ['ocr_fp16', '--set', str(set_dir), '--out', str(out), '--network', 'rec']
    assert real_compare.main(args) == 0
    assert 'MEASURED MISS' in capsys.readouterr().out  # 9 of 10 lines: below 0.99


def _yolo_files(tmp_path: Path, box_shift: float, batch_differs: bool) -> tuple[Path, str]:
    rows = np.zeros((2, real_compare.MAX_ROWS, 6), dtype=np.float32)
    for k in range(2):
        rows[k, 0] = [10, 10, 110, 90, 0.9, 1]
    ref = tmp_path / 'ref.npz'
    save_npz(ref, {'rows': rows})
    got = rows.copy()
    got[:, 0, 0] += box_shift
    prefix = str(tmp_path / 'got')
    got.astype('<f4').tofile(f'{prefix}.f32')
    alone = got[:1].copy()
    if batch_differs:
        alone[0, 0, 4] += 1e-7
    alone.astype('<f4').tofile(f'{prefix}b1.f32')
    return ref, prefix


def test_the_yolo_judge_passes_equal_rows_and_fails_a_planted_box_error(tmp_path: Path) -> None:
    ref, prefix = _yolo_files(tmp_path, 0.0, False)
    args = ['yolo', '--ref', str(ref), '--prefix', prefix, '--task', 'detect']
    assert real_compare.main(args) == 0
    ref, prefix = _yolo_files(tmp_path / 'b', 0.05, False)  # 0.05 px against the 1e-3 px bar
    assert (
        real_compare.main(['yolo', '--ref', str(ref), '--prefix', prefix, '--task', 'detect']) == 1
    )


def test_the_yolo_judge_fails_a_batch_that_is_not_the_image_alone(tmp_path: Path) -> None:
    ref, prefix = _yolo_files(tmp_path, 0.0, True)
    assert (
        real_compare.main(['yolo', '--ref', str(ref), '--prefix', prefix, '--task', 'detect']) == 1
    )


def test_the_scrfd_judge_passes_equal_heads_and_fails_a_scaled_one(tmp_path: Path) -> None:
    hw = (64, 64)
    per_image = sum((hw[0] // s) * (hw[1] // s) * 2 * (1 + 4 + 10) for s in (8, 16, 32))
    rng = np.random.default_rng(1)
    heads = rng.uniform(0, 1, size=(2, per_image)).astype('<f4')
    ref = tmp_path / 'ref.npz'
    np.savez(ref, heads=heads)
    prefix = tmp_path / 'run'
    heads.tofile(f'{prefix}.b8.f32')
    heads.tofile(f'{prefix}.b1.f32')
    args = ['scrfd', '--ref', str(ref), '--cand', str(prefix), '--hw', '64x64']
    assert real_compare.main(args) == 0
    (heads * 1.01).astype('<f4').tofile(f'{prefix}.b8.f32')  # a weight off by one percent
    assert real_compare.main(args) == 1


def test_the_prepared_set_judge_reads_two_runs_of_one_set_and_holds_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _bars(tmp_path, monkeypatch, det='fp32', rec='fp32')
    set_dir, a, b = tmp_path / 'set', tmp_path / 'a', tmp_path / 'b'
    for folder in (set_dir, a, b):
        folder.mkdir()
    (set_dir / 'manifest.json').write_text(
        json.dumps({'kind': 'det', 'items': [{'file': 'x', 'h': 8, 'w': 8, 'n': 2}]})
    )
    mask = np.zeros((2, 8, 8), dtype='<f4')
    mask[:, :4] = 0.9
    mask.tofile(a / 'x.map.f32')
    other = mask.copy()
    other[1, :4, :4] = 0.0  # half of the second mask leaves: IoU 0.5
    other.tofile(b / 'x.map.f32')
    args = ['ocr_set', '--set', str(set_dir), '--a', str(a), '--b', str(b), '--network', 'det']
    assert real_compare.main(args) == 0  # a miss that auto accounts for
    assert 'MEASURED MISS' in capsys.readouterr().out
    _bars(tmp_path, monkeypatch, det='evidence', rec='fp32')
    _evidence(tmp_path, monkeypatch, None)
    assert real_compare.main(args) == 1  # auto goes by rows that are not there
    _evidence(tmp_path, monkeypatch, 'ocr_det')
    assert real_compare.main(args) == 0
    assert (
        real_compare.main([*args[:-1], 'rec']) == 2
    )  # a det set is no rec set: unusable, not a pass


def test_the_device_runner_expands_the_shell_forms_of_the_main_inputs_file() -> None:
    """The host's inputs file is the one a shell sources (`export NAME=${NAME:-default}`); the runner reads it as text and
    expands only these forms, from the environment."""
    lib = (run_real.RUNNER.parent / 'lib' / 'expand_value.sh').read_text(encoding='utf-8')
    assert 'source "$ROOT/scripts/test/lib/expand_value.sh"' in RUNNER_TEXT
    script = lib + 'expand_value "$1"\n'
    env = {'PATH': '/usr/bin:/bin', 'HAVE': 'set', 'LD_LIBRARY_PATH': '/old'}

    def expand(value: str) -> str:
        done = subprocess.run(
            ['/bin/bash', '-c', script, 'x', value],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        return done.stdout

    assert expand('/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}') == '/libs:/old'
    assert expand('${MISSING:-/default}/out') == '/default/out'
    assert expand('${HAVE:-/default}') == 'set'
    assert expand('/x${MISSING:+:never}') == '/x'
    assert expand('$(touch /tmp/never_run)') == '$(touch /tmp/never_run)'


def test_the_device_runner_keeps_to_its_own_store_and_the_ignored_tests() -> None:
    assert 'rm -rf "$ROOT/engine/target/nextest"' not in RUNNER_TEXT
    assert 'rm -rf "$store"' in RUNNER_TEXT
    assert '--run-ignored only' in RUNNER_TEXT
    assert '--run-ignored all' not in RUNNER_TEXT
