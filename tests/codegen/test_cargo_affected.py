"""cargo_affected.py: the crates a commit needs cargo to prove (plan 11 section 2.2)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

import cargo_affected as ca
import pytest


# leaf <- mid <- top ; devonly dev-depends on leaf, devuser depends on devonly ; lone depends on nothing
GRAPH: dict[str, list[tuple[str, str | None]]] = {
    'leaf': [],
    'mid': [('leaf', None)],
    'top': [('mid', None)],
    'devonly': [('leaf', 'dev')],
    'devuser': [('devonly', None)],
    'buildy': [('leaf', 'build')],
    'lone': [('serde', None)],
}


def metadata(root: Path) -> dict:
    packages = []
    for name, deps in GRAPH.items():
        directory = root / 'engine' / 'crates' / name
        packages.append(
            {
                'name': name,
                'manifest_path': str(directory / 'Cargo.toml'),
                'dependencies': [{'name': d, 'kind': kind} for d, kind in deps],
            }
        )
    return {'packages': packages}


def scope(
    root: Path,
    *files: str,
    forced_workspace: bool = False,
    merge_files: list[str] | bool | None = False,
) -> ca.Scope:
    return ca.decide(
        list(files),
        root,
        metadata(root),
        forced_workspace=forced_workspace,
        merge_files=merge_files,
    )


def test_a_leaf_change_selects_it_and_every_dependent_kind(tmp_path: Path) -> None:
    got = scope(tmp_path, 'engine/crates/leaf/src/lib.rs')
    assert got.packages == ['buildy', 'devonly', 'leaf', 'mid', 'top']
    assert not got.workspace


def test_a_dev_dependency_is_not_passed_on_to_the_dependents(tmp_path: Path) -> None:
    # devuser builds devonly's library, which does not contain its dev-dependency leaf
    assert 'devuser' not in scope(tmp_path, 'engine/crates/leaf/src/lib.rs').packages
    assert scope(tmp_path, 'engine/crates/devonly/src/lib.rs').packages == ['devonly', 'devuser']


def test_a_name_in_both_kinds_is_followed_as_a_normal_dependency(tmp_path: Path) -> None:
    meta = metadata(tmp_path)
    mid = next(p for p in meta['packages'] if p['name'] == 'mid')
    mid['dependencies'].append({'name': 'leaf', 'kind': 'dev'})
    got = ca.decide(['engine/crates/leaf/src/lib.rs'], tmp_path, meta)
    assert 'top' in got.packages


def test_a_top_change_selects_only_itself(tmp_path: Path) -> None:
    assert scope(tmp_path, 'engine/crates/top/src/main.rs').packages == ['top']


def test_an_external_dependency_is_not_a_member_edge(tmp_path: Path) -> None:
    assert scope(tmp_path, 'engine/crates/lone/Cargo.toml').packages == ['lone']


def test_a_tracked_model_config_selects_the_crate_that_parses_it(tmp_path: Path) -> None:
    meta = metadata(tmp_path)
    meta['packages'].append(
        {
            'name': 'frame_engine',
            'manifest_path': str(tmp_path / 'engine/crates/frame_engine/Cargo.toml'),
            'dependencies': [],
        }
    )
    got = ca.decide(['models/yolo26_small_trt/config.pbtxt'], tmp_path, meta)
    assert got.packages == ['frame_engine']


def test_the_longest_crate_directory_owns_a_nested_file(tmp_path: Path) -> None:
    meta = metadata(tmp_path)
    meta['packages'].append(
        {
            'name': 'nested',
            'manifest_path': str(tmp_path / 'engine/crates/lone/inner/Cargo.toml'),
            'dependencies': [],
        }
    )
    got = ca.decide(['engine/crates/lone/inner/src/lib.rs'], tmp_path, meta)
    assert got.packages == ['nested']


@pytest.mark.parametrize(
    'path',
    [
        'engine/Cargo.lock',
        'engine/Cargo.toml',
        'engine/rust-toolchain.toml',
        'engine/kernels/rust-toolchain.toml',
        'engine/.cargo/config.toml',
        'engine/clippy.toml',
        'engine/kernels/manifest.toml',
        'engine/xtask-not-a-member/src/main.rs',
    ],
)
def test_workspace_wide_files_select_the_whole_workspace(tmp_path: Path, path: str) -> None:
    got = scope(tmp_path, 'engine/crates/top/src/main.rs', path)
    assert got.workspace
    assert ca.render(got, 'args') == '--workspace'


@pytest.mark.parametrize(
    'path',
    [
        'engine/deny.toml',
        'engine/rustfmt.toml',
        'engine/kernels/README.md',
        'engine/video_engine/src/pipeline/a.cpp',
        'src/main.py',
        'docs/design/a.md',
    ],
)
def test_files_with_no_rust_effect_select_nothing(tmp_path: Path, path: str) -> None:
    got = scope(tmp_path, path)
    assert got.kind == 'none'
    assert ca.render(got, 'args') == ''


def test_a_markdown_file_inside_a_crate_still_selects_the_crate(tmp_path: Path) -> None:
    assert 'leaf' in scope(tmp_path, 'engine/crates/leaf/README.md').packages


def test_the_forced_workspace_and_missing_metadata_fail_closed(tmp_path: Path) -> None:
    assert ca.decide(
        ['engine/crates/top/a.rs'], tmp_path, metadata(tmp_path), forced_workspace=True
    ).workspace
    assert ca.decide(['engine/crates/top/a.rs'], tmp_path, None).workspace


def test_an_unreadable_merge_diff_selects_the_whole_workspace(tmp_path: Path) -> None:
    got = scope(tmp_path, 'engine/crates/top/a.rs', merge_files=None)
    assert got.workspace
    assert 'merge' in got.reason


def test_a_merge_is_scoped_by_its_diff_against_the_first_parent_alone(tmp_path: Path) -> None:
    # pre-commit also passes every file that differs from the second parent (the mainline's own
    # earlier changes, `git diff -m <tree> HEAD MERGE_HEAD`); those are already tested and not the merge.
    got = scope(
        tmp_path,
        'engine/Cargo.lock',
        'engine/crates/top/a.rs',
        merge_files=['engine/crates/lone/src/lib.rs'],
    )
    assert got.packages == ['lone']


def test_a_merge_that_changes_the_lock_file_selects_the_whole_workspace(tmp_path: Path) -> None:
    got = scope(tmp_path, merge_files=['engine/crates/lone/src/lib.rs', 'engine/Cargo.lock'])
    assert got.workspace


def test_a_merge_of_one_crate_selects_it_and_its_dependents(tmp_path: Path) -> None:
    got = scope(tmp_path, merge_files=['engine/crates/leaf/src/lib.rs'])
    assert got.packages == ['buildy', 'devonly', 'leaf', 'mid', 'top']


def test_doctest_args_name_only_the_crates_with_a_library(tmp_path: Path) -> None:
    meta = metadata(tmp_path)
    kinds = {'mid': ['bin'], 'top': ['proc-macro']}
    for pkg in meta['packages']:
        pkg['targets'] = [{'kind': kinds.get(pkg['name'], ['lib'])}, {'kind': ['test']}]
    got = ca.decide(['engine/crates/mid/src/main.rs'], tmp_path, meta)
    assert ca.render(got, 'doctest-args') == '-p top'
    assert ca.render(ca.Scope(workspace=True), 'doctest-args') == '--workspace'
    binary_only = ca.decide(['engine/crates/lone/src/main.rs'], tmp_path, metadata(tmp_path))
    assert ca.render(binary_only, 'doctest-args') == ''


def test_render_formats(tmp_path: Path) -> None:
    got = scope(tmp_path, 'engine/crates/lone/a.rs', 'engine/crates/top/a.rs')
    assert ca.render(got, 'args') == '-p lone -p top'
    assert ca.render(got, 'names') == 'lone\ntop'
    assert json.loads(ca.render(got, 'json'))['scope'] == 'packages'
    assert ca.render(ca.Scope(workspace=True), 'names') == 'WORKSPACE'


def git(root: Path, *args: str) -> None:
    subprocess.run(
        [
            'git',
            '-c',
            'user.name=t',
            '-c',
            'user.email=t@example.com',
            '-c',
            'commit.gpgsign=false',
            *args,
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )


def commit_file(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    git(root, 'add', rel)
    git(root, 'commit', '-q', '-m', f'add {rel}')


def test_a_merge_in_progress_uses_the_whole_merge_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(tmp_path, 'init', '-q', '-b', 'main')
    commit_file(tmp_path, 'engine/crates/lone/a.rs', 'a\n')
    git(tmp_path, 'checkout', '-q', '-b', 'lane')
    commit_file(tmp_path, 'engine/crates/leaf/a.rs', 'leaf\n')
    git(tmp_path, 'checkout', '-q', 'main')
    commit_file(tmp_path, 'engine/crates/lone/b.rs', 'b\n')
    git(tmp_path, 'merge', '-q', '--no-ff', '--no-commit', 'lane')
    assert ca.merge_in_progress(tmp_path)

    meta_file = tmp_path.parent / f'{tmp_path.name}-meta.json'
    meta_file.write_text(json.dumps(metadata(tmp_path)), encoding='utf-8')
    # pre-commit passes no file for a clean merge; the diff against the first parent still holds leaf.
    assert ca.main(['--repo-root', str(tmp_path), '--metadata', str(meta_file)]) == 0
    assert capsys.readouterr().out.split() == [
        '-p',
        'buildy',
        '-p',
        'devonly',
        '-p',
        'leaf',
        '-p',
        'mid',
        '-p',
        'top',
    ]


def test_no_merge_means_only_the_passed_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(tmp_path, 'init', '-q', '-b', 'main')
    commit_file(tmp_path, 'engine/crates/lone/a.rs', 'a\n')
    assert not ca.merge_in_progress(tmp_path)
    meta_file = tmp_path.parent / f'{tmp_path.name}-meta.json'
    meta_file.write_text(json.dumps(metadata(tmp_path)), encoding='utf-8')
    ca.main(['--repo-root', str(tmp_path), '--metadata', str(meta_file), 'engine/crates/top/x.rs'])
    assert capsys.readouterr().out.split() == ['-p', 'top']


@pytest.mark.native
def test_the_real_workspace_graph_has_no_unknown_member_edges() -> None:
    meta = ca.read_metadata(ca.REPO_ROOT)
    if meta is None:
        pytest.skip('no cargo toolchain on this host')
    packages = ca.parse_metadata(meta, ca.REPO_ROOT)
    names = {p.name for p in packages}
    assert {'gpu_nn', 'frame_engine'} <= names
    got = ca.scope_of(['engine/crates/gpu_runtime/src/lib.rs'], packages)
    assert 'gpu_runtime' in got.packages
    assert 'frame_engine' in got.packages


def manifest_metadata() -> dict:
    """The real workspace in the shape of `cargo metadata --no-deps`, from the manifests (no cargo needed)."""
    engine = ca.REPO_ROOT / 'engine'
    workspace = tomllib.loads((engine / 'Cargo.toml').read_text(encoding='utf-8'))['workspace']
    shared = workspace.get('dependencies', {})
    kinds = {'dependencies': None, 'dev-dependencies': 'dev', 'build-dependencies': 'build'}
    packages = []
    for pattern in workspace['members']:
        for directory in sorted(engine.glob(pattern)):
            manifest = tomllib.loads((directory / 'Cargo.toml').read_text(encoding='utf-8'))
            tables = [manifest, *manifest.get('target', {}).values()]
            dependencies = []
            for table in tables:
                for key, kind in kinds.items():
                    for name, declared in table.get(key, {}).items():
                        inherited = isinstance(declared, dict) and declared.get('workspace')
                        spec = shared[name] if inherited else declared
                        real = spec.get('package', name) if isinstance(spec, dict) else name
                        dependencies.append({'name': real, 'kind': kind})
            packages.append(
                {
                    'name': manifest['package']['name'],
                    'manifest_path': str(directory / 'Cargo.toml'),
                    'dependencies': dependencies,
                }
            )
    return {'packages': packages}


# A path written in a Rust source: relative with `..`, or from the repository root or `engine/`.
PATH_LITERAL = re.compile(r'"((?:[^"\\\n]*\.\./|engine/crates/|crates/)[^"\\\n]*)"')


def reads_of_other_crates(packages: list[ca.Package]) -> set[tuple[str, str]]:
    """(reader crate, path in another crate) for every path literal in the workspace's Rust sources."""
    root = ca.REPO_ROOT
    directories = {root / p.directory: p.name for p in packages}
    found = set()
    for directory, reader in directories.items():
        for source in directory.rglob('*.rs'):
            # xtask writes its `crates/...` literals into fixture trees; LibRaw is third-party C++
            if 'LibRaw' in source.parts:
                continue
            for literal in PATH_LITERAL.findall(source.read_text(encoding='utf-8')):
                if reader == 'xtask' and literal.startswith('crates/'):
                    continue
                bases = (directory, source.parent, root, root / 'engine')
                for base in bases:
                    target = Path(os.path.normpath(f'{base}/{literal.lstrip("/")}'))
                    owners = [d for d in directories if d in target.parents]
                    if not target.exists() or not owners or owners[0] == directory:
                        continue
                    path = target.relative_to(root).as_posix()
                    found.add((reader, f'{path}/probe' if target.is_dir() else path))
                    break
    return found


def real_packages() -> list[ca.Package]:
    return ca.parse_metadata(manifest_metadata(), ca.REPO_ROOT)


def test_a_frame_engine_change_selects_only_the_crates_that_need_it() -> None:
    got = ca.scope_of(['engine/crates/frame_engine/src/lib.rs'], real_packages())
    # op_engine_client dev-depends on it; gpu_ctx_gate's test reads every crate's sources
    assert got.packages == ['frame_engine', 'gpu_ctx_gate', 'op_engine_client']


def test_a_file_another_crate_reads_selects_that_crate() -> None:
    packages = real_packages()
    reads = reads_of_other_crates(packages)
    # the scan must see the two reads that have no dependency edge at all, or it proves nothing
    assert ('frame_engine_loadgen', 'engine/crates/gpu_frame/proto/probe') in reads
    assert any(r == 'op_api' and '/frame_engine/tests/golden/' in p for r, p in reads)
    missed = sorted(
        (reader, path)
        for reader, path in reads
        if reader not in ca.scope_of([path], packages).packages
    )
    assert not missed, f'changing the file does not run the crate that reads it: {missed}'


def test_the_protos_select_the_dependents_of_the_crates_built_from_them() -> None:
    got = ca.scope_of(['engine/crates/gpu_frame/proto/grpc_service.proto'], real_packages())
    assert {'frame_engine', 'frame_engine_loadgen', 'op_engine_client'} <= set(got.packages)
    # frame_engine_loadgen's library holds the generated types, so its dependents run too
    assert 'op_upload_loadgen' in got.packages


def test_every_shared_input_exists() -> None:
    names = {p.name for p in real_packages()}
    for pattern, readers in (*ca.BUILD_INPUTS.items(), *ca.TEST_INPUTS.items()):
        assert list(ca.REPO_ROOT.glob(pattern.removesuffix('/*'))), f'{pattern} is gone: delete it'
        assert set(readers) <= names, f'{pattern}: unknown crate in {readers}'
