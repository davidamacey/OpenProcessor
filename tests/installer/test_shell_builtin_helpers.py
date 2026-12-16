"""Plan 28, card I1: the installer's bash built-ins give the same answers as the commands they replaced.

Each test sources ``setup-openprocessor.sh`` (``OP_SOURCE_ONLY=1``) and runs the helper next to the old command on
the same input, so it proves equality and not a hand-written expectation. The library half (scripts/lib/) is card I2.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import SCRIPT


if TYPE_CHECKING:
    from pathlib import Path


def bash(script: str, cwd: Path, *, path: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``script`` after sourcing the installer, on a minimal environment."""
    env = {
        'PATH': path or '/usr/bin:/bin',
        'HOME': str(cwd),
        'LANG': 'C.UTF-8',
        'OP_SOURCE_ONLY': '1',
    }
    return subprocess.run(
        ['bash', '-c', f'source {shlex.quote(str(SCRIPT))}; {script}'],
        check=False,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )


def counting_path(tmp_path: Path, tool: str) -> tuple[str, Path]:
    """A PATH whose first entry holds a wrapper of ``tool`` that logs one line per call, then runs the real one."""
    real = next(p for p in ('/usr/bin', '/bin') if os.access(f'{p}/{tool}', os.X_OK))
    shim = tmp_path / 'countbin'
    shim.mkdir(exist_ok=True)
    log = tmp_path / f'{tool}.calls'
    log.touch()
    wrapper = shim / tool
    wrapper.write_text(
        f'#!/bin/bash\necho "$*" >> {shlex.quote(str(log))}\nexec {real}/{tool} "$@"\n'
    )
    wrapper.chmod(0o755)
    return f'{shim}:/usr/bin:/bin', log


# --- H1: the checksum list and the batched hash run ------------------------------------------------

# four distinct valid-looking sha256 values
H = [f'{n:064x}' for n in range(1, 5)]

SUMS_CASES = {
    'plain': f'{H[0]}  a\n{H[1]}  b\n',
    'binary_star': f'{H[0]} *a\n{H[1]}  b\n',
    'both_forms_first_wins': f'{H[0]}  a\n{H[1]} *a\n',
    'both_forms_star_first': f'{H[1]} *a\n{H[0]}  a\n',
    'name_with_space': f'{H[0]}  a b\n{H[1]}  c\n',
    'leading_blanks': f'  {H[0]}  a\n\t{H[1]}\tb\n',
    'crlf': f'{H[0]}  a\r\n{H[1]}  b\r\n',
    'no_final_newline': f'{H[0]}  a\n{H[1]}  b',
    'blank_and_short_lines': f'\n{H[0]}\n\n{H[1]}  b\n',
    'path_names': f'{H[0]}  dir/x.txt\n{H[1]} *dir/y.txt\n',
}
LOOKUP_NAMES = ['a', 'b', 'c', 'a b', '*a', 'dir/x.txt', 'dir/y.txt', 'missing', 'x.txt']


@pytest.mark.parametrize('case', sorted(SUMS_CASES))
def test_sums_table_answers_like_the_awk_lookup(tmp_path: Path, case: str) -> None:
    sums = tmp_path / 'SHA256SUMS'
    sums.write_bytes(SUMS_CASES[case].encode())
    names = ' '.join(shlex.quote(n) for n in LOOKUP_NAMES)
    script = f"""
        _sums_load {shlex.quote(str(sums))}
        for n in {names}; do
            old="$(awk -v p="$n" '($2 == p || $2 == "*" p) {{ print $1; exit }}' {shlex.quote(str(sums))})"
            new="${{_OP_SUMS["n:${{n}}"]:-}}"
            printf '%s|%s|%s\\n' "$n" "$old" "$new"
        done
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    rows = [ln.split('|') for ln in out.stdout.splitlines()]
    assert len(rows) == len(LOOKUP_NAMES)
    for name, old, new in rows:
        assert new == old, f'{case}: {name!r}: awk gave {old!r}, the table {new!r}'
    # the table is not vacuously empty: the plain case finds both names
    if case == 'plain':
        assert {r[0]: r[2] for r in rows}['a'] == H[0]


def staged_tree(root: Path, files: dict[str, bytes]) -> Path:
    tree = root / 'stage'
    for rel, data in files.items():
        f = tree / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return tree


def sums_for(root: Path, files: dict[str, bytes], *, skip: str = '', wrong: str = '') -> Path:
    lines = []
    for rel, data in files.items():
        if rel == skip:
            continue
        digest = hashlib.sha256(b'other' if rel == wrong else data).hexdigest()
        lines.append(f'{digest}  {rel}\n')
    sums = root / 'SHA256SUMS'
    sums.write_text(''.join(lines))
    return sums


TREE = {
    'release-manifest.txt': b'm\n',
    'a.sh': b'echo a\n',
    'sub/b.txt': b'b\n',
    'sub/c d.txt': b'c\n',
}
TREE_NO_SPACE = {k: v for k, v in TREE.items() if ' ' not in k}

PER_FILE_LOOP = """
    _sums_load SUMS
    first_bad=""
    while IFS= read -r -d '' f; do
        rel="${f#STAGE/}"
        if ! verify_against_sums SUMS "$f" "$rel" 2>/dev/null; then first_bad="$rel"; break; fi
    done < <(find STAGE -type f -print0)
    echo "OLD:${first_bad}"
"""


def run_tree_check(
    tmp_path: Path, stage: Path, sums: Path
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    path, log = counting_path(tmp_path, 'sha256sum')
    script = f"""
        _sums_load {shlex.quote(str(sums))}
        verify_tree_against_sums {shlex.quote(str(sums))} {shlex.quote(str(stage))} 2>&1
        echo "RC:$? BAD:${{VERIFY_BAD_REL}}"
    """
    out = bash(script, tmp_path, path=path)
    return out, log.read_text().splitlines()


def old_first_bad(tmp_path: Path, stage: Path, sums: Path) -> str:
    loop = PER_FILE_LOOP.replace('STAGE', shlex.quote(str(stage))).replace(
        'SUMS', shlex.quote(str(sums))
    )
    out = bash(loop, tmp_path)
    assert out.returncode == 0, out.stderr
    return next(ln for ln in out.stdout.splitlines() if ln.startswith('OLD:'))[4:]


def test_tree_check_passes_with_one_hash_run(tmp_path: Path) -> None:
    stage = staged_tree(tmp_path, TREE_NO_SPACE)
    sums = sums_for(tmp_path, TREE_NO_SPACE)
    out, calls = run_tree_check(tmp_path, stage, sums)
    assert 'RC:0 ' in out.stdout, out.stdout
    assert len(calls) == 1, calls
    assert old_first_bad(tmp_path, stage, sums) == ''


@pytest.mark.parametrize(
    ('kind', 'message'),
    [('wrong', 'checksum mismatch for'), ('skip', 'SHA256SUMS has no entry for')],
)
@pytest.mark.parametrize('victim', ['a.sh', 'sub/b.txt', 'release-manifest.txt'])
def test_tree_check_names_the_same_first_bad_file_as_the_per_file_loop(
    tmp_path: Path, kind: str, message: str, victim: str
) -> None:
    stage = staged_tree(tmp_path, TREE_NO_SPACE)
    sums = sums_for(tmp_path, TREE_NO_SPACE, **{kind: victim})
    out, calls = run_tree_check(tmp_path, stage, sums)
    assert f'{message} {victim}' in out.stdout, out.stdout
    assert f'RC:1 BAD:{victim}' in out.stdout
    assert len(calls) == 1
    assert old_first_bad(tmp_path, stage, sums) == victim


def test_tree_check_refuses_a_name_the_awk_lookup_never_matched(tmp_path: Path) -> None:
    """A name with a space has no entry for awk's second field; it is refused here the same way."""
    stage = staged_tree(tmp_path, TREE)
    sums = sums_for(tmp_path, TREE)
    out, _ = run_tree_check(tmp_path, stage, sums)
    assert 'SHA256SUMS has no entry for sub/c d.txt' in out.stdout, out.stdout
    assert 'RC:1 ' in out.stdout
    assert old_first_bad(tmp_path, stage, sums) == 'sub/c d.txt'


@pytest.mark.parametrize('name', ['we\\ird.txt', 'new\nline.txt', 'car\rriage.txt'])
def test_tree_check_refuses_a_backslash_cr_or_newline_in_a_name(tmp_path: Path, name: str) -> None:
    files = {**TREE_NO_SPACE, name: b'x'}
    stage = staged_tree(tmp_path, files)
    sums = sums_for(tmp_path, TREE_NO_SPACE)
    out, calls = run_tree_check(tmp_path, stage, sums)
    assert 'RC:1 ' in out.stdout, out.stdout
    assert 'a backslash, a carriage return or a newline' in out.stdout
    # the reason is in the log; VERIFY_BAD_REL stays the offending path, never prose
    # text-mode capture turns a CR into a newline; compare in that form
    assert out.stdout.split('BAD:', 1)[1] == f'{name}\n'.replace('\r', '\n')
    assert calls == []


def test_tree_check_of_an_empty_folder_hashes_nothing(tmp_path: Path) -> None:
    """sha256sum with no file operand reads stdin and would hang or hash nothing."""
    (tmp_path / 'stage').mkdir()
    sums = sums_for(tmp_path, {})
    out, calls = run_tree_check(tmp_path, tmp_path / 'stage', sums)
    assert 'RC:0 ' in out.stdout, out.stdout
    assert calls == []


def test_single_file_hash_matches_sha256sum_and_cut(tmp_path: Path) -> None:
    f = tmp_path / 'f.bin'
    f.write_bytes(b'\x00payload\xff')
    out = bash(
        f'a="$(_sha256 {shlex.quote(str(f))})"; b="$(sha256sum {shlex.quote(str(f))} | cut -d" " -f1)"; echo "$a|$b"',
        tmp_path,
    )
    got, want = out.stdout.strip().split('|')
    assert got == want == hashlib.sha256(f.read_bytes()).hexdigest()


def test_verify_against_sums_refuses_a_list_downloaded_again_without_a_reload(
    tmp_path: Path,
) -> None:
    """The table is keyed by path: a new download over the loaded list drops it, and a caller that forgets to
    reload is refused instead of being checked against the old list."""
    rel = tmp_path / 'rel'
    rel.mkdir()
    f = tmp_path / 'f'
    f.write_bytes(b'one')
    sums = tmp_path / 'SHA256SUMS'
    sums.write_text(f'{hashlib.sha256(b"one").hexdigest()}  f\n')
    (rel / 'SHA256SUMS').write_text(f'{hashlib.sha256(b"two").hexdigest()}  f\n')
    sums_q, f_q = shlex.quote(str(sums)), shlex.quote(str(f))
    script = f"""
        OP_RELEASE_DIR={shlex.quote(str(rel))}
        _sums_load {sums_q}
        verify_against_sums {sums_q} {f_q} f && echo first-ok
        _dl file://{rel}/SHA256SUMS {sums_q}
        printf two > {f_q}
        verify_against_sums {sums_q} {f_q} f && echo stale-ok
        _sums_load {sums_q}
        verify_against_sums {sums_q} {f_q} f && echo reloaded-ok
    """
    out = bash(script, tmp_path)
    assert out.stdout.split() == ['first-ok', 'reloaded-ok'], out.stderr
    assert 'is not loaded' in out.stderr


def test_verifiers_refuse_a_list_nobody_loaded(tmp_path: Path) -> None:
    f = tmp_path / 'f'
    f.write_bytes(b'one')
    stage = staged_tree(tmp_path, {'f': b'one'})
    sums = sums_for(tmp_path, {'f': b'one'})
    sums_q = shlex.quote(str(sums))
    script = f"""
        verify_against_sums {sums_q} {shlex.quote(str(f))} f && echo single-ok
        verify_tree_against_sums {sums_q} {shlex.quote(str(stage))} && echo tree-ok
        _sums_load {shlex.quote(str(tmp_path / 'other'))} 2>/dev/null
        verify_tree_against_sums {sums_q} {shlex.quote(str(stage))} && echo tree-other-ok
        true
    """
    out = bash(script, tmp_path)
    assert out.stdout == '', out.stdout
    assert out.stderr.count('is not loaded') == 3, out.stderr


# --- H2: the directory of a path, and placing the staged release -----------------------------------

DIR_ACCEPTED = [
    'a',
    'a/b',
    '/a/b',
    '/a',
    'a//b',
    './a',
    '../a/b',
    'with space/x y',
    '-dash/-file',
    'a/b/c/d.txt',
    '/a//b',
    'a///b',
]
DIR_REFUSED = ['', 'a/', '/', '//', '//a', 'a/b/']


@pytest.mark.parametrize('path', DIR_ACCEPTED)
def test_dir_of_equals_dirname(tmp_path: Path, path: str) -> None:
    out = bash(
        f'_dir_of {shlex.quote(path)} got; echo "$got"; dirname -- {shlex.quote(path)}', tmp_path
    )
    assert out.returncode == 0, out.stderr
    got, want = out.stdout.splitlines()
    assert got == want


@pytest.mark.parametrize('path', DIR_REFUSED)
def test_dir_of_refuses_the_forms_dirname_reads_differently(tmp_path: Path, path: str) -> None:
    """The release paths are relative files without a trailing slash; any other form fails closed."""
    out = bash(f'_dir_of {shlex.quote(path)} got', tmp_path)
    assert out.returncode == 1, out.stdout


OLD_INSTALL_STAGED = r"""
old_install_staged() {
    local staging="$1" path flags f rel
    local -A flag_of=()
    while IFS=$'\t' read -r path flags; do
        flag_of["$path"]="$flags"
    done < <(manifest_entries "${staging}/release-manifest.txt")
    while IFS= read -r -d '' f; do
        rel="${f#"$staging"/}"
        [[ "$rel" == ".env" ]] && continue
        if [[ "${flag_of[$rel]:-}" == *preserve* && -e "${OP_DIR}/${rel}" ]]; then
            continue
        fi
        mkdir -p "${OP_DIR}/$(dirname "$rel")"
        _place_file "$f" "${OP_DIR}/${rel}"
        if [[ "${flag_of[$rel]:-}" == *exec* ]]; then
            chmod 755 "${OP_DIR}/${rel}"
        else
            chmod 644 "${OP_DIR}/${rel}"
        fi
    done < <(find "$staging" -type f -print0)
    rm -rf "$staging"
}
"""

RELEASE_FILES = {
    'release-manifest.txt': (
        'release-manifest.txt\nREADME.md\nsetup.sh\texec\nscripts/run.sh\texec\n'
        'config/keep.yml\tpreserve\nconfig/new.yml\tpreserve\ndeep/a/b/c.txt\n# comment\n'
    ),
    'README.md': 'readme\n',
    'setup.sh': '#!/bin/bash\n',
    'scripts/run.sh': '#!/bin/bash\necho run\n',
    'config/keep.yml': 'from the release\n',
    'config/new.yml': 'new from the release\n',
    'deep/a/b/c.txt': 'deep\n',
    '.env': 'NEVER_PLACED=1\n',
}


def fill_stage(stage: Path) -> None:
    for i, (rel, text) in enumerate(RELEASE_FILES.items()):
        f = stage / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        f.chmod(0o600 if i % 2 else 0o666)  # not the final mode: the install must set 644 or 755
        os.utime(f, ns=(1_700_000_000_000_000_000 + i, 1_700_000_000_000_000_000 + i * 1000))


def tree_state(root: Path) -> dict[str, tuple[int, int, str]]:
    return {
        str(p.relative_to(root)): (p.stat().st_mode & 0o7777, p.stat().st_mtime_ns, p.read_text())
        for p in sorted(root.rglob('*'))
        if p.is_file()
    }


def place(tmp_path: Path, name: str, fn: str, path: str | None = None):
    stage, inst = tmp_path / f'{name}_stage', tmp_path / f'{name}_inst'
    fill_stage(stage)
    (inst / 'config').mkdir(parents=True)
    (inst / 'config' / 'keep.yml').write_text('mine\n')
    os.utime(inst / 'config' / 'keep.yml', ns=(1_600_000_000_000_000_000,) * 2)
    script = f'{OLD_INSTALL_STAGED}\nOP_DIR={shlex.quote(str(inst))}; umask 077; {fn} {shlex.quote(str(stage))}'
    return bash(script, tmp_path, path=path), stage, inst


def test_install_staged_places_what_the_old_loop_placed(tmp_path: Path) -> None:
    old, old_stage, old_inst = place(tmp_path, 'old', 'old_install_staged')
    assert old.returncode == 0, old.stderr
    new, new_stage, new_inst = place(tmp_path, 'new', 'install_staged')
    assert new.returncode == 0, new.stderr
    assert tree_state(new_inst) == tree_state(old_inst)
    state = tree_state(new_inst)
    assert state['config/keep.yml'][2] == 'mine\n'  # preserve-flagged and present: untouched
    assert (
        state['config/new.yml'][2] == 'new from the release\n'
    )  # preserve-flagged and absent: placed
    assert '.env' not in state
    assert state['setup.sh'][0] == 0o755
    assert state['scripts/run.sh'][0] == 0o755
    assert state['README.md'][0] == state['deep/a/b/c.txt'][0] == 0o644
    assert state['README.md'][1] == 1_700_000_000_000_000_000 + 1000 * 1  # cp -p kept the mtime
    assert not list(new_inst.rglob('*.op-new'))
    assert not new_stage.exists()
    assert not old_stage.exists()


def test_install_staged_starts_few_processes(tmp_path: Path) -> None:
    """Per file only the copy and the rename remain; directories and modes are one call each."""
    calls = {}
    path = '/usr/bin:/bin'
    for tool in ('dirname', 'chmod', 'mkdir'):
        path, calls[tool] = counting_path(tmp_path, tool)
    new, _, _ = place(tmp_path, 'new', 'install_staged', path=path)
    assert new.returncode == 0, new.stderr
    assert calls['dirname'].read_text() == ''
    assert len(calls['chmod'].read_text().splitlines()) <= 2
    assert len(calls['mkdir'].read_text().splitlines()) <= 1


# --- H3: the writers do not chmod a file mktemp made 0600 ------------------------------------------


def counting_all(tmp_path: Path, tools: tuple[str, ...]) -> tuple[str, dict[str, Path]]:
    path, logs = '/usr/bin:/bin', {}
    for tool in tools:
        path, logs[tool] = counting_path(tmp_path, tool)
    return path, logs


@pytest.mark.parametrize('umask', ['000', '022', '077'])
def test_env_write_is_mode_600_and_starts_neither_dirname_nor_chmod(
    tmp_path: Path, umask: str
) -> None:
    env = tmp_path / 'inst' / '.env'
    env.parent.mkdir()
    env.write_text('A=1\nKEY=old\nB=2\nKEY=dup\nLAST=x')
    path, logs = counting_all(tmp_path, ('dirname', 'chmod'))
    script = f"umask {umask}; v='new value=with equals'; _env_write {shlex.quote(str(env))} KEY v; _env_write {shlex.quote(str(env))} ADDED v"
    out = bash(script, tmp_path, path=path)
    assert out.returncode == 0, out.stderr
    assert (
        env.read_text()
        == 'A=1\nKEY=new value=with equals\nB=2\nLAST=x\nADDED=new value=with equals\n'
    )
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert not [p for p in env.parent.iterdir() if p.name.startswith('.env.')]
    assert logs['dirname'].read_text() == ''
    assert logs['chmod'].read_text() == ''


def test_env_write_failure_leaves_the_target_and_no_temp_file(tmp_path: Path) -> None:
    inst = tmp_path / 'inst'
    inst.mkdir()
    target = inst / '.env'
    target.write_text('KEEP=1\n')
    failing = tmp_path / 'failbin'
    failing.mkdir()
    (failing / 'mv').write_text('#!/bin/bash\nexit 1\n')
    (failing / 'mv').chmod(0o755)
    out = bash(
        f'v=x; _env_write {shlex.quote(str(target))} KEY v',
        tmp_path,
        path=f'{failing}:/usr/bin:/bin',
    )
    assert out.returncode == 1
    assert target.read_text() == 'KEEP=1\n'
    assert not [p for p in inst.iterdir() if p.name.startswith('.env.')]


@pytest.mark.parametrize('umask', ['000', '022', '077'])
def test_state_write_is_mode_600_and_starts_no_chmod(tmp_path: Path, umask: str) -> None:
    inst = tmp_path / 'inst'
    (inst / '.install').mkdir(parents=True)
    path, logs = counting_all(tmp_path, ('chmod',))
    script = (
        f'umask {umask}; OP_DIR={shlex.quote(str(inst))}; STATE_FILE="$OP_DIR/.install/state.json"; '
        'OP_PROJECT=p; OP_REAL_DIR="$OP_DIR"; INSTALL_REF=v9; state_write'
    )
    out = bash(script, tmp_path, path=path)
    assert out.returncode == 0, out.stderr
    state = inst / '.install' / 'state.json'
    assert json.loads(state.read_text())['version'] == 'v9'
    assert stat.S_IMODE(state.stat().st_mode) == 0o600
    assert not [p for p in state.parent.iterdir() if p.name.startswith('state.') and p != state]
    assert logs['chmod'].read_text() == ''


# --- H4: the installer's own lookups ---------------------------------------------------------------

PLAN = (
    'ENCODER=pe\nAPI_PORT=4603\nAPI_PORT_X=9\nEMPTY=\nEQ=a=b=c\nDUP=first\nDUP=second\nCR=win\r\n'
    'warn=one\nLAST=nonewline'
)
PLAN_KEYS = [
    'ENCODER',
    'API_PORT',
    'API_PORT_X',
    'API',
    'EMPTY',
    'EQ',
    'DUP',
    'CR',
    'warn',
    'LAST',
    'MISSING',
]


def test_plan_get_answers_like_the_awk_lookup_and_never_fails(tmp_path: Path) -> None:
    keys = ' '.join(shlex.quote(k) for k in PLAN_KEYS)
    script = f"""
        set -eE
        plan={shlex.quote(PLAN)}
        for k in {keys}; do
            old="$(printf '%s\\n' "$plan" | awk -v k="$k" 'index($0, k "=") == 1 {{ print substr($0, length(k) + 2); exit }}')"
            new="$(plan_get "$plan" "$k")"
            printf '%s|%s|%s\\n' "$k" "${{old//$'\\r'/<CR>}}" "${{new//$'\\r'/<CR>}}"
        done
        echo survived
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.rstrip('\n').split('\n')
    assert lines[-1] == 'survived'
    seen = {}
    for row in lines[:-1]:
        key, old, new = row.split('|')
        assert new == old, f'{key}: awk {old!r}, built-in {new!r}'
        seen[key] = new
    assert seen['DUP'] == 'first'
    assert seen['EQ'] == 'a=b=c'
    assert seen['API_PORT'] == '4603'
    assert seen['MISSING'] == ''
    assert seen['LAST'] == 'nonewline'


LOCK = 'api=repo/api:1@sha256:aa\nb=x=y\nb=second\nnoequals\nc=\nlast=final'


def test_lock_value_answers_like_the_awk_lookup(tmp_path: Path) -> None:
    lock = tmp_path / 'images.lock'
    lock.write_text(LOCK)  # no newline at the end
    keys = ' '.join(['api', 'b', 'noequals', 'c', 'last', 'ap', 'missing'])
    script = f"""
        set -eE
        for k in {keys}; do
            old="$(awk -F= -v k="$k" '$1 == k {{ print substr($0, length(k) + 2); exit }}' {shlex.quote(str(lock))})"
            new="$(lock_value {shlex.quote(str(lock))} "$k")"
            printf '%s|%s|%s\\n' "$k" "$old" "$new"
        done
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    rows = [r.split('|') for r in out.stdout.rstrip('\n').split('\n')]
    assert len(rows) == 7
    for key, old, new in rows:
        assert new == old, f'{key}: awk {old!r}, built-in {new!r}'
    assert {r[0]: r[2] for r in rows}['b'] == 'x=y'


def test_lock_value_keeps_a_carriage_return_like_awk(tmp_path: Path) -> None:
    lock = tmp_path / 'images.lock'
    lock.write_bytes(b'api=repo/api:1@sha256:aa\r\nweb=repo/web:1@sha256:bb\r\n')
    script = f"""
        for k in api web missing; do
            old="$(awk -F= -v k="$k" '$1 == k {{ print substr($0, length(k) + 2); exit }}' {shlex.quote(str(lock))})"
            new="$(lock_value {shlex.quote(str(lock))} "$k")"
            printf '%s|%s|%s\\n' "$k" "${{old//$'\\r'/<CR>}}" "${{new//$'\\r'/<CR>}}"
        done
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    rows = [r.split('|') for r in out.stdout.rstrip('\n').split('\n')]
    for key, old, new in rows:
        assert new == old, f'{key}: awk {old!r}, built-in {new!r}'
    assert {r[0]: r[2] for r in rows}['api'] == 'repo/api:1@sha256:aa<CR>'


def test_lock_value_on_a_missing_lock_answers_2_like_awk(tmp_path: Path) -> None:
    missing = shlex.quote(str(tmp_path / 'none.lock'))
    out = bash(
        f'awk -F= \'$1 == "k"\' {missing} 2>/dev/null; echo "awk:$?"; lock_value {missing} k; echo "new:$?"',
        tmp_path,
    )
    assert out.stdout.split() == ['awk:2', 'new:2'], out.stderr


def test_lookups_start_no_awk(tmp_path: Path) -> None:
    lock = tmp_path / 'images.lock'
    lock.write_text(LOCK)
    path, log = counting_path(tmp_path, 'awk')
    script = (
        f'plan={shlex.quote(PLAN)}; for i in 1 2 3; do plan_get "$plan" DUP >/dev/null; '
        f'lock_value {shlex.quote(str(lock))} b >/dev/null; done'
    )
    out = bash(script, tmp_path, path=path)
    assert out.returncode == 0, out.stderr
    assert log.read_text() == ''


TEMPLATE = (
    '# comment=1\nAPI_PORT=4603\nAPI_PORT_X=9\nEMPTY=\nEQ=a=b=c\nDUP=first\nDUP=last\nCR=win\r\n'
    '=novalue-key\nNOEQUALS\nTAIL=nonewline'
)
TEMPLATE_KEYS = [
    'API_PORT',
    'API_PORT_X',
    'API',
    'EMPTY',
    'EQ',
    'DUP',
    'CR',
    'NOEQUALS',
    'TAIL',
    'MISSING',
]


def installed_template(tmp_path: Path, text: str = TEMPLATE) -> Path:
    inst = tmp_path / 'inst'
    inst.mkdir(exist_ok=True)
    (inst / 'env.template').write_text(text)
    return inst


def test_template_get_answers_like_read_env_var(tmp_path: Path) -> None:
    inst = installed_template(tmp_path)
    keys = ' '.join(shlex.quote(k) for k in TEMPLATE_KEYS)
    script = f"""
        OP_DIR={shlex.quote(str(inst))}
        for k in {keys}; do
            old="$(read_env_var "$OP_DIR/env.template" "$k")"; old_rc=$?
            new=""; template_get new "$k"; new_rc=$?
            printf '%s|%s|%s|%s|%s\\n' "$k" "$old_rc" "${{old//$'\\r'/<CR>}}" "$new_rc" "${{new//$'\\r'/<CR>}}"
        done
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    rows = [r.split('|') for r in out.stdout.rstrip('\n').split('\n')]
    assert len(rows) == len(TEMPLATE_KEYS)
    for key, old_rc, old, new_rc, new in rows:
        assert (new_rc, new) == (old_rc, old), f'{key}: read_env_var {old!r}, template_get {new!r}'
    got = {r[0]: r[4] for r in rows}
    assert got['DUP'] == 'last'
    assert got['EQ'] == 'a=b=c'
    assert got['API_PORT'] == '4603'


def test_template_get_reads_the_file_once_and_again_after_install_staged(tmp_path: Path) -> None:
    inst = installed_template(tmp_path, 'K=1\nL=2\n')
    stage = tmp_path / 'stage'
    stage.mkdir()
    (stage / 'release-manifest.txt').write_text('release-manifest.txt\nenv.template\n')
    (stage / 'env.template').write_text('K=2\nL=2\n')
    path, log = counting_path(tmp_path, 'awk')
    script = f"""
        OP_DIR={shlex.quote(str(inst))}
        for k in K L K L K; do template_get v "$k"; done
        template_get before K
        install_staged {shlex.quote(str(stage))}
        template_get after K
        echo "$before $after"
    """
    out = bash(script, tmp_path, path=path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ['1', '2']
    # one awk for the first load, one for the manifest of install_staged, one for the reload after it
    assert len(log.read_text().splitlines()) == 3, log.read_text()


def test_template_get_reloads_after_restore_install_files(tmp_path: Path) -> None:
    inst = installed_template(tmp_path, 'K=1\n')
    backup = tmp_path / 'backup'
    backup.mkdir()
    (backup / 'env.template').write_text('K=restored\n')
    script = f"""
        OP_DIR={shlex.quote(str(inst))}
        template_get before K
        restore_install_files {shlex.quote(str(backup))}
        template_get after K
        echo "$before $after"
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ['1', 'restored']


def test_template_get_does_not_clobber_a_caller_variable_named_like_its_locals(
    tmp_path: Path,
) -> None:
    inst = installed_template(tmp_path, 'K=1\n')
    out = bash(
        f'OP_DIR={shlex.quote(str(inst))}; template_get line K; template_get file K; echo "$line $file"',
        tmp_path,
    )
    assert out.stdout.split() == ['1', '1'], out.stderr
