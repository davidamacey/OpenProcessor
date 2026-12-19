"""``scripts/lib/legacy_models.sh``: the 0.8.0 upgrade of detectors uploaded or promoted in 0.7.0.

Such a model has only a 0.7.0 engine (``model.plan``), which the 0.8.0 engine cannot load; the engine refuses to
start with one in ``OP_MODEL_PRELOAD``. The upgrade takes it out of the list before the start, converts it again
(``export/convert_legacy.py``, here a ``dc`` stub that answers like it) once the stack is healthy, puts it back,
and names what could not be converted. No Docker: temp folders and bash only.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

LIB = REPO_ROOT / 'scripts' / 'lib'
BUILTIN = 'yolov11_small_trt_end2end'


def _bash(
    root: Path, body: str, *, dc: str = 'dc() { return 0; }'
) -> subprocess.CompletedProcess[str]:
    script = (
        f'source {LIB}/model_setup.sh; source {LIB}/legacy_models.sh; {dc}; ROOT="$1"; OP_DIR="$1"; '
        f'sleep() {{ :; }}; {body}'
    )
    return subprocess.run(
        ['bash', '-c', script, 'x', str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _model(root: Path, name: str, *versions: tuple[int, tuple[str, ...]]) -> None:
    for number, files in versions:
        folder = root / 'models' / name / str(number)
        folder.mkdir(parents=True)
        for file in files:
            (folder / file).write_bytes(b'x')


def _legacy(root: Path, name: str) -> None:
    _model(root, name, (1, ('model.plan',)))


def _env(root: Path, preload: str) -> Path:
    env = root / '.env'
    env.write_text(f'OP_FOO=1\nOP_MODEL_PRELOAD={preload}\n# OP_MODEL_PRELOAD=old\nOP_BAR=2\n')
    return env


def _rows(root: Path) -> list[list[str]]:
    state = root / '.install' / 'legacy_models.tsv'
    return [line.split('\t') for line in state.read_text().splitlines()] if state.exists() else []


def test_only_a_model_that_holds_just_a_0_7_0_engine_and_no_group_installs_is_found(
    tmp_path: Path,
) -> None:
    _legacy(tmp_path, 'car')
    _legacy(tmp_path, BUILTIN)
    _model(tmp_path, 'bus', (1, ('model.json', 'model.safetensors')))
    _model(tmp_path, 'van', (1, ('model.plan',)), (2, ('model.json', 'model.safetensors')))
    _model(tmp_path, 'truck', (1, ('model.json', 'model.safetensors')), (2, ('model.plan',)))
    (tmp_path / 'models' / 'seeded').mkdir()
    (tmp_path / 'models' / 'seeded' / 'config.pbtxt').write_text('x')

    done = _bash(tmp_path, 'legacy_models_find "$ROOT" | sort')

    assert done.stdout.split() == ['car', 'truck']


def test_a_preloaded_model_leaves_the_list_and_is_recorded_and_the_env_is_kept(
    tmp_path: Path,
) -> None:
    _legacy(tmp_path, 'car')
    env = _env(tmp_path, f'{BUILTIN},car,plate_reader')
    before = env.read_text()

    done = _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    assert done.returncode == 0, done.stderr
    assert env.read_text() == before.replace(
        f'{BUILTIN},car,plate_reader', f'{BUILTIN},plate_reader'
    )
    assert (tmp_path / '.env.pre-0.8.0').read_text() == before
    assert (tmp_path / '.env.pre-0.8.0').stat().st_mode & 0o777 == 0o600
    assert _rows(tmp_path) == [['car', 'held', '1', 'waiting for the conversion']]


def test_a_model_that_was_not_preloaded_changes_no_env_and_is_recorded_as_such(
    tmp_path: Path,
) -> None:
    _legacy(tmp_path, 'car')
    env = _env(tmp_path, BUILTIN)
    before = env.read_text()

    assert _bash(tmp_path, 'legacy_models_hold "$ROOT"').returncode == 0

    assert env.read_text() == before
    assert not (tmp_path / '.env.pre-0.8.0').exists()
    assert _rows(tmp_path)[0][:3] == ['car', 'held', '0']


def test_a_second_run_keeps_that_it_was_preloaded(tmp_path: Path) -> None:
    _legacy(tmp_path, 'car')
    _env(tmp_path, f'{BUILTIN},car')
    assert _bash(tmp_path, 'legacy_models_hold "$ROOT"; legacy_models_hold "$ROOT"').returncode == 0
    assert _rows(tmp_path)[0][:3] == ['car', 'held', '1']


def test_the_dry_run_changes_nothing_and_says_what_it_would_do(tmp_path: Path) -> None:
    _legacy(tmp_path, 'car')
    env = _env(tmp_path, f'{BUILTIN},car')
    before = env.read_text()

    done = _bash(tmp_path, 'legacy_models_hold "$ROOT" --dry-run')

    assert env.read_text() == before
    assert _rows(tmp_path) == []
    assert 'DRY: car' in done.stderr


def _dc(answer: str) -> str:
    """A ``dc`` that answers the conversion with ``answer`` and records each call, one per line."""
    return (
        f'dc() {{ printf "%s\\n" "$*" >> "$ROOT/dc.args"; '
        f'case "$*" in *convert_legacy*) printf \'{answer}\';; esac; }}'
    )


def test_a_converted_model_goes_back_into_the_list_and_its_row_goes(tmp_path: Path) -> None:
    _legacy(tmp_path, 'car')
    env = _env(tmp_path, f'{BUILTIN},car')
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    done = _bash(
        tmp_path,
        'legacy_models_convert "$ROOT"; echo "restored=$LEGACY_MODELS_RESTORED"',
        dc=_dc('converted\\tcar\\t1\\n'),
    )

    assert done.returncode == 0, done.stderr
    assert 'restored=1' in done.stdout
    assert f'OP_MODEL_PRELOAD={BUILTIN},car\n' in env.read_text()
    assert _rows(tmp_path) == []
    assert (tmp_path / 'dc.args').read_text().splitlines()[0] == (
        'run --rm --no-deps -T --entrypoint python model-export-worker '
        '/app/export/convert_legacy.py car'
    )


def test_a_converted_model_that_was_not_preloaded_is_not_added_to_the_list(
    tmp_path: Path,
) -> None:
    _legacy(tmp_path, 'car')
    env = _env(tmp_path, BUILTIN)
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    done = _bash(
        tmp_path,
        'legacy_models_convert "$ROOT"; echo "restored=$LEGACY_MODELS_RESTORED"',
        dc=_dc('converted\\tcar\\t1\\n'),
    )

    assert 'restored=0' in done.stdout
    assert f'OP_MODEL_PRELOAD={BUILTIN}\n' in env.read_text()
    assert _rows(tmp_path) == []


NEEDED = (
    '{"model": "car", "version": 1, "family": "yolo", "precision": "fp16", "profiles": [], '
    '"max_batch": 8, "opt_batch": 8, "required": true}'
)


def _engines_dc() -> str:
    """A ``dc`` that converts ``car``, lists an engine of ``car`` and of ``other`` and keeps what the build got."""
    other = NEEDED.replace('"car"', '"other"')
    return (
        'dc() { printf "%s\\n" "$*" >> "$ROOT/dc.args"; case "$*" in '
        "*convert_legacy*) printf 'converted\\tcar\\t1\\n';; "
        f"*'engines needed'*) printf '%s\\n' '{NEEDED}' '{other}';; "
        '*build_engines*) cat > "$ROOT/built.txt";; esac; }'
    )


def test_the_converted_models_get_their_tensorrt_engines_from_the_engines_step(
    tmp_path: Path,
) -> None:
    """The installer's engines group ran before the stack started, when the 0.7.0 model had no weights; its
    engines are built once it is converted, by the same step (owner decision 18 Dec)."""
    _legacy(tmp_path, 'car')
    _env(tmp_path, BUILTIN)
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    done = _bash(tmp_path, 'legacy_models_convert "$ROOT"', dc=_engines_dc())

    assert done.returncode == 0, done.stderr
    calls = (tmp_path / 'dc.args').read_text().splitlines()
    assert calls[1] == 'run --rm --no-deps -T frame-engine engines needed --all --model-dir /models'
    assert calls[2].startswith(
        'run --rm --no-deps -T engine-build python /app/export/trt/build_engines.py'
    )
    assert (tmp_path / 'built.txt').read_text() == NEEDED + '\n', 'only the converted model'


def test_the_rust_executor_builds_no_engine_for_a_converted_model(tmp_path: Path) -> None:
    _legacy(tmp_path, 'car')
    _env(tmp_path, BUILTIN)
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    done = _bash(
        tmp_path, 'OP_FRAME_ENGINE_EXECUTOR=rust legacy_models_convert "$ROOT"', dc=_engines_dc()
    )

    assert done.returncode == 0, done.stderr
    assert len((tmp_path / 'dc.args').read_text().splitlines()) == 1


def test_a_model_that_could_not_be_converted_stays_out_of_the_list_and_is_named(
    tmp_path: Path,
) -> None:
    _legacy(tmp_path, 'car')
    _legacy(tmp_path, 'bus')
    env = _env(tmp_path, f'{BUILTIN},car,bus')
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    done = _bash(
        tmp_path,
        'legacy_models_convert "$ROOT"; legacy_models_summary "$ROOT"',
        dc=_dc(
            'failed\\tcar\\tit was promoted from the run r1; promote the run again\\nskipped\\tbus\\tno stored weights\\n'
        ),
    )

    assert 'car' not in env.read_text()
    assert 'bus' not in env.read_text()
    assert f'OP_MODEL_PRELOAD={BUILTIN}\n' in env.read_text()
    assert sorted(row[:2] for row in _rows(tmp_path)) == [['bus', 'skipped'], ['car', 'failed']]
    assert 'car: it was promoted from the run r1; promote the run again' in done.stdout
    assert 'bus: no stored weights' in done.stdout
    assert '--repair' in done.stdout


def test_a_conversion_that_did_not_run_fails_every_model_with_the_log_named(
    tmp_path: Path,
) -> None:
    _legacy(tmp_path, 'car')
    _env(tmp_path, f'{BUILTIN},car')
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')

    done = _bash(tmp_path, 'legacy_models_convert "$ROOT"', dc='dc() { echo boom >&2; return 1; }')

    assert done.returncode == 0
    [row] = _rows(tmp_path)
    assert row[:3] == ['car', 'failed', '1']
    assert 'legacy_models.log' in row[3]
    assert 'boom' in (tmp_path / '.install' / 'logs' / 'legacy_models.log').read_text()


def test_a_fixed_model_is_converted_on_the_next_run(tmp_path: Path) -> None:
    _legacy(tmp_path, 'car')
    env = _env(tmp_path, f'{BUILTIN},car')
    _bash(tmp_path, 'legacy_models_hold "$ROOT"')
    _bash(tmp_path, 'legacy_models_convert "$ROOT"', dc=_dc('failed\\tcar\\tgone\\n'))
    assert _rows(tmp_path)[0][:3] == ['car', 'failed', '1']

    _bash(
        tmp_path,
        'legacy_models_hold "$ROOT"; legacy_models_convert "$ROOT"',
        dc=_dc('converted\\tcar\\t1\\n'),
    )

    assert _rows(tmp_path) == []
    assert f'OP_MODEL_PRELOAD={BUILTIN},car\n' in env.read_text()


def test_nothing_is_said_or_run_without_a_recorded_model(tmp_path: Path) -> None:
    done = _bash(
        tmp_path,
        'legacy_models_convert "$ROOT"; legacy_models_summary "$ROOT"',
        dc='dc() { exit 9; }',
    )
    assert (done.returncode, done.stdout) == (0, '')


def test_the_installer_holds_before_the_start_and_converts_after_the_health_check() -> None:
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    hold = text.index('legacy_models_hold "$OP_DIR"')
    no_start = text.index('--no-start: configuration and images are ready')
    convert = text.index('legacy_models_convert "$OP_DIR"')
    health = text.index('run_health || health_rc=1')
    assert hold < no_start < health < convert
    assert 'legacy_models.sh' in text
    summary = (REPO_ROOT / 'scripts' / 'lib' / 'install_summary.sh').read_text()
    assert 'legacy_models_summary' in summary
