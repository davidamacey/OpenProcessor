"""The library half of plan 28 (docs/design/v080_rust/28_installer_process_count_plan.md, card I2; the setup half,
card I1, is test_shell_builtin_helpers.py): the shell libraries in scripts/lib/ use bash built-ins where a process
only did string work, with the same results.

Each process the installer starts costs a fork and an exec. A shim directory first on PATH counts the calls of
awk, tr, dirname and chmod and then runs the real tool, so a test can say how many processes a library call
starts and that the answer did not change.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from compose._helpers import REPO_ROOT


LIB = REPO_ROOT / 'scripts' / 'lib'
COUNTED = ('awk', 'tr', 'dirname', 'chmod')


def _shims(tmp_path: Path) -> tuple[Path, Path]:
    shim_dir = tmp_path / 'shims'
    shim_dir.mkdir()
    log = tmp_path / 'calls.log'
    log.touch()
    for tool in COUNTED:
        shim = shim_dir / tool
        shim.write_text(f'#!/bin/bash\necho {tool} >> "{log}"\nexec /usr/bin/{tool} "$@"\n')
        shim.chmod(0o755)
    return shim_dir, log


def _run(
    tmp_path: Path, script: str, cwd: Path = REPO_ROOT, env: dict[str, str] | None = None
) -> tuple[subprocess.CompletedProcess[str], dict[str, int]]:
    shim_dir, log = _shims(tmp_path)
    proc = subprocess.run(
        ['bash', '-c', script, 'x'],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env={'PATH': f'{shim_dir}:/usr/bin:/bin', 'HOME': str(tmp_path), **(env or {})},
    )
    calls = log.read_text().split()
    return proc, {tool: calls.count(tool) for tool in COUNTED}


def _install(tmp_path: Path, env_lines: list[str]) -> Path:
    install = tmp_path / 'install'
    install.mkdir()
    (install / 'docker-compose.yml').write_text('services: {}\n')
    (install / '.env').write_text('\n'.join(env_lines) + '\n')
    return install


# --- the multi-key reader --------------------------------------------------------------------------------------

ENV_BODY = (
    'API_PORT=4603\n'
    'API_PORT_X=1\n'
    'EMPTY=\n'
    'EQ=a=b=c\n'
    'REPEAT=first\n'
    'REPEAT=last\n'
    'CRLF=win\r\n'
    '# COMMENTED=1\n'
    '=novalue\n'
    'NOEOL=tail'
)
KEYS = ['API_PORT', 'API_PORT_X', 'EMPTY', 'EQ', 'REPEAT', 'CRLF', 'COMMENTED', 'NOEOL', 'MISSING']


def test_env_get_keys_equals_env_get_key_for_every_edge_case(tmp_path: Path) -> None:
    """The oracle is env_get_key on the same file: value, unset-ness, `=` in a value, a prefix key, CRLF, last wins."""
    env = tmp_path / 'one.env'
    env.write_bytes(ENV_BODY.encode())
    script = f"""source scripts/lib/env_generator.sh
declare -A got=()
env_get_keys got "{' '.join(KEYS)}" "{env}"
for k in {' '.join(KEYS)}; do
    if want="$(env_get_key "{env}" "$k")"; then
        [[ -v got[$k] && "${{got[$k]}}" == "$want" ]] || echo "DIFF $k"
    else
        [[ ! -v got[$k] ]] || echo "DIFF unset $k"
    fi
done
echo done
"""
    proc, counts = _run(tmp_path, script)
    assert proc.stdout.split() == ['done'], proc.stdout + proc.stderr
    assert counts['awk'] >= 1


def test_env_get_keys_later_file_wins_and_costs_one_awk(tmp_path: Path) -> None:
    first, second = tmp_path / 'managed.env', tmp_path / 'user.env'
    first.write_text('A=managed\nB=managed\n')
    second.write_text('B=user\nC=user\n')
    script = f"""source scripts/lib/env_generator.sh
declare -A got=()
env_get_keys got "A B C D" "{first}" "{second}"
echo "${{got[A]}} ${{got[B]}} ${{got[C]}} ${{got[D]:-unset}}"
"""
    proc, counts = _run(tmp_path, script)
    assert proc.stdout.split() == ['managed', 'user', 'user', 'unset'], proc.stderr
    assert counts['awk'] == 1


# --- compose settings: one awk per compose_file_args, no tr -----------------------------------------------------


def test_compose_file_args_reads_the_settings_with_one_awk_and_no_tr(tmp_path: Path) -> None:
    install = _install(
        tmp_path,
        [
            'OP_LAYOUT=HOME',
            'OP_QUARANTINE_OVERLAY=True',
            'OP_CORE_ENCODER=MobileCLIP',
            'OP_FACES_ENABLED=No',
        ],
    )
    proc, counts = _run(
        tmp_path, f'source scripts/lib/compose_files.sh; compose_file_args "{install}"'
    )
    assert proc.returncode == 0, proc.stderr
    assert counts['tr'] == 0
    assert counts['awk'] <= 1


def test_compose_file_args_list_is_unchanged_by_upper_case_values(tmp_path: Path) -> None:
    install = _install(tmp_path, ['OP_QUARANTINE_OVERLAY=TRUE', 'OP_DATA_DIR=/srv/d'])
    overlays = install / 'deploy' / 'compose'
    overlays.mkdir(parents=True)
    for name in ('quarantine', 'data-dir'):
        (overlays / f'docker-compose.{name}.yml').write_text('services: {}\n')
    proc, _ = _run(
        tmp_path,
        f'source scripts/lib/compose_files.sh; compose_file_args "{install}"; printf "%s\\n" "${{COMPOSE_FILE_ARGS[@]}}"',
    )
    files = [line for line in proc.stdout.splitlines() if line != '-f']
    assert [Path(f).name for f in files] == [
        'docker-compose.yml',
        'docker-compose.data-dir.yml',
        'docker-compose.quarantine.yml',
    ], proc.stderr


def test_a_value_changed_between_two_calls_is_read_afresh_and_the_shell_still_wins(
    tmp_path: Path,
) -> None:
    install = _install(tmp_path, ['OP_QUARANTINE_OVERLAY=false'])
    overlays = install / 'deploy' / 'compose'
    overlays.mkdir(parents=True)
    (overlays / 'docker-compose.quarantine.yml').write_text('services: {}\n')
    script = f"""source scripts/lib/compose_files.sh
compose_file_args "{install}"; echo "off ${{#COMPOSE_FILE_ARGS[@]}}"
printf 'OP_QUARANTINE_OVERLAY=true\\n' > "{install}/.env"
compose_file_args "{install}"; echo "on ${{#COMPOSE_FILE_ARGS[@]}}"
OP_QUARANTINE_OVERLAY=false compose_file_args "{install}"; echo "shell ${{#COMPOSE_FILE_ARGS[@]}}"
compose_setting "{install}" OP_QUARANTINE_OVERLAY
"""
    proc, _ = _run(tmp_path, script)
    assert proc.stdout.splitlines() == ['off 2', 'on 4', 'shell 2', 'true'], proc.stderr


@pytest.mark.parametrize(
    ('value', 'want'),
    [
        ('', 'pe_text_encoder'),
        ('pe', 'pe_text_encoder'),
        ('PE', 'pe_text_encoder'),
        ('MobileCLIP', 'mobileclip2_s2_text_encoder'),
        ('MOBILECLIP', 'mobileclip2_s2_text_encoder'),
        ('other', ''),
        ('PÉ', ''),
        ('ÉCOLE', ''),
    ],
)
def test_lower_casing_by_expansion_takes_the_same_branch_as_tr(
    tmp_path: Path, value: str, want: str
) -> None:
    install = _install(tmp_path, [f'OP_CORE_ENCODER={value}', 'OP_FACES_ENABLED=false'])
    (install / 'docker-compose.yml').write_text(
        '      - OP_FRAME_ENGINE_PRELOAD=${OP_MODEL_PRELOAD:-stock}\n'
    )
    proc, counts = _run(
        tmp_path,
        f'source scripts/lib/compose_files.sh; compose_model_preload "{install}"',
        env={'LC_ALL': 'C.UTF-8'},
    )
    assert proc.stdout.strip().split(',')[-1] == want, proc.stderr
    assert counts['tr'] == 0


# --- the library directory of a sourced file -------------------------------------------------------------------


def test_no_library_file_runs_dirname_on_its_own_path() -> None:
    offenders = [
        p.name for p in sorted(LIB.glob('*.sh')) if 'dirname "${BASH_SOURCE' in p.read_text()
    ]
    assert offenders == []


@pytest.mark.parametrize(
    'name',
    [
        'compose_files.sh',
        'cli_layout.sh',
        'env_generator.sh',
        'host_sizing.sh',
        'model_groups.sh',
        'bind_dirs.sh',
    ],
)
@pytest.mark.parametrize('form', ['relative', 'bare', 'absolute'])
def test_a_library_file_sources_its_neighbours_from_any_path_form(
    tmp_path: Path, name: str, form: str
) -> None:
    cwd, ref = {
        'relative': (REPO_ROOT, f'scripts/lib/{name}'),
        'bare': (LIB, name),
        'absolute': (tmp_path, str(LIB / name)),
    }[form]
    proc, counts = _run(tmp_path, f'source "{ref}"', cwd=cwd)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ''
    assert counts['dirname'] == 0


@pytest.mark.parametrize('form', ['relative', 'bare', 'absolute'])
def test_config_sh_project_dir_equals_the_dirname_chain(tmp_path: Path, form: str) -> None:
    cwd, ref = {
        'relative': (REPO_ROOT, 'scripts/lib/config.sh'),
        'bare': (LIB, 'config.sh'),
        'absolute': (tmp_path, str(LIB / 'config.sh')),
    }[form]
    script = (
        f'ref="{ref}"; want="$(dirname "$(dirname "$(dirname "$ref")")")"; '
        'source "$ref"; [[ "$PROJECT_DIR" == "$want" ]] && echo same || echo "differ $PROJECT_DIR vs $want"'
    )
    proc, counts = _run(tmp_path, script, cwd=cwd)
    assert proc.stdout.strip().splitlines()[-1] == 'same', proc.stdout + proc.stderr
    assert counts['dirname'] == 3


# --- temp files: mktemp creates mode 600, so no chmod follows ---------------------------------------------------


def test_env_set_key_and_state_drop_write_mode_600_without_dirname_or_chmod(tmp_path: Path) -> None:
    env = tmp_path / 'e.env'
    env.write_text('A=1\n')
    state = tmp_path / 'state.json'
    state.write_text('{\n  "upgrade_backup": "b",\n  "x": 1\n}\n')
    script = f"""source scripts/lib/env_generator.sh; source scripts/lib/install_state.sh
env_set_key "{env}" B 2 && env_unset_key "{env}" A && state_drop_upgrade_record "{state}"
stat -c '%a' "{env}" "{state}"
cat "{env}"
"""
    proc, counts = _run(tmp_path, script)
    assert proc.stdout.split() == ['dropped', '600', '600', 'B=2'], proc.stderr
    assert counts['dirname'] == 0
    assert counts['chmod'] == 0
    assert 'upgrade_backup' not in state.read_text()


def test_model_setup_record_writes_mode_600_without_chmod(tmp_path: Path) -> None:
    groups = tmp_path / 'groups.tsv'
    groups.write_text('old\tdone\t1\n')
    script = f"""MODEL_SETUP_GROUPS_FILE="{groups}"; source scripts/lib/model_setup.sh
_ms_record faces done 7
stat -c '%a' "{groups}"; cat "{groups}"
"""
    proc, counts = _run(tmp_path, script)
    assert proc.stdout.split() == ['600', 'old', 'done', '1', 'faces', 'done', '7'], proc.stderr
    assert counts['chmod'] == 0
