"""check_layering.py: import-direction contracts, one permanent reasoned exception, no baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import check_layering as guard
import pytest


if TYPE_CHECKING:
    from conftest import ScratchRepo


_FACTORY = 'src/clients/exempt.py'
_FACTORY_SOURCE = 'from src.services.thing import g\n'
_EXCEPTION = f'{_FACTORY} -> src.services.thing'


@pytest.fixture(autouse=True)
def _one_permanent_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    # the real list is empty; the rule that an exception passes, covers one file and goes stale is
    # tested on this one
    monkeypatch.setitem(guard.PERMANENT_EXCEPTIONS, _EXCEPTION, 'a test')


def run(repo: ScratchRepo) -> int:
    # The permanent exception must still have its import, or the guard reports it stale.
    if not (repo.root / _FACTORY).exists():
        repo.write(_FACTORY, _FACTORY_SOURCE)
    return guard.main(['--root', str(repo.root)])


def test_a_function_level_router_import_in_a_service_fails(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'src/services/_probe.py',
        'def f():\n    from src.routers.curation import _common\n    return _common\n',
    )
    assert run(scratch_repo) == 1


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        ('src/services/a.py', 'import src.routers.curation\n'),
        ('src/clients/a.py', 'from src.routers import models\n'),
        ('src/core/a.py', 'from src.routers.x import y\n'),
        ('src/config/a.py', 'from src.routers.x import y\n'),
        ('src/utils/a.py', 'from src.routers.x import y\n'),
        ('src/schemas/a.py', 'from src.routers.x import y\n'),
        ('scripts/curation/a.py', 'from src.routers.x import y\n'),
        ('src/clients/b.py', 'from src.services.x import y\n'),
        ('src/clients/c.py', 'import src.services\n'),
        ('src/services/d.py', 'from fastapi import HTTPException\n'),
        ('src/clients/d.py', 'import starlette.responses\n'),
        ('src/config/d.py', 'from fastapi import Depends\n'),
        ('src/utils/d.py', 'from starlette.requests import Request\n'),
        ('src/schemas/d.py', 'from fastapi import UploadFile\n'),
        ('src/config/e.py', 'from src.services.x import y\n'),
        ('src/utils/e.py', 'from src.clients.x import y\n'),
        ('src/schemas/e.py', 'from src.clients import x\n'),
        ('src/domain/a.py', 'from src.routers.x import y\n'),
        ('src/domain/b.py', 'from fastapi import HTTPException\n'),
        ('src/domain/c.py', 'from src.services.x import y\n'),
        ('src/domain/d.py', 'import src.clients.x\n'),
        # a share never reads the knowledge graph (plan section 11, rule 7), by any import form
        ('src/services/sharing/a.py', 'from src.db.repos.graph_reads import x\n'),
        ('src/services/sharing/b.py', 'import src.db.repos.graph_fact_reads\n'),
        ('src/services/sharing/c.py', 'from src.db.repos import graph_entities\n'),
        ('src/services/sharing/d.py', 'from src.db.repos import albums, graph_relations\n'),
    ],
)
def test_each_contract_is_enforced(scratch_repo: ScratchRepo, path: str, source: str) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo) == 1


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        ('src/routers/a.py', 'from fastapi import APIRouter\nfrom src.services.x import y\n'),
        ('src/routers/b.py', 'from src.routers.c import d\n'),
        ('src/services/a.py', 'from src.clients.x import y\nfrom src.config import z\n'),
        ('src/clients/a.py', 'from src.config import z\nfrom src.utils.q import r\n'),
        ('src/main.py', 'from src.routers.a import router\nfrom fastapi import FastAPI\n'),
        ('scripts/codegen/a.py', 'from src.routers.a import router\n'),
        ('scripts/curation/a.py', 'from src.services.x import y\nfrom src.clients.z import w\n'),
        ('tests/a.py', 'from src.routers.a import router\nfrom fastapi import FastAPI\n'),
        ('src/services/b.py', 'import fastapi_utils_not_fastapi\n'),
        ('src/domain/ok.py', 'from src.config import z\nfrom src.utils.q import r\n'),
        ('src/clients/ok.py', 'from src.domain.x import y\n'),
        ('src/services/ok.py', 'from src.domain.x import y\n'),
        ('src/services/sharing/ok.py', 'from src.db.repos import albums, library_albums\n'),
        ('src/services/library/graph_ok.py', 'from src.db.repos import graph_entities\n'),
    ],
)
def test_allowed_directions_pass(scratch_repo: ScratchRepo, path: str, source: str) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo) == 0


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        # the database layer stays below services, clients and the web
        ('src/db/a.py', 'from src.services.x import y\n'),
        ('src/db/a.py', 'import src.clients\n'),
        ('src/db/a.py', 'from src.routers import x\n'),
        ('src/db/a.py', 'from fastapi import Depends\n'),
        ('src/db/models/a.py', 'import starlette.requests\n'),
        # pure layers never reach the database
        ('src/domain/a.py', 'from src.db import engine\n'),
        ('src/config/a.py', 'import src.db.models\n'),
        ('src/utils/a.py', 'from src.db.session import project_tx\n'),
        ('src/schemas/a.py', 'from src.db import base\n'),
        # scripts and everything else may use only the runtime leaf of the task layer
        ('scripts/curation/a.py', 'from src.tasks import app\n'),
        ('scripts/curation/a.py', 'import src.tasks.families_a\n'),
        # the task layer carries no web stack
        ('src/tasks/a.py', 'from fastapi import FastAPI\n'),
        ('src/tasks/families_a.py', 'import starlette\n'),
        ('src/tasks/a.py', 'from src.routers.x import y\n'),
        # the runtime leaf imports only db, config, domain, utils (even inside a function)
        ('src/tasks/runtime/a.py', 'from src.services.x import y\n'),
        ('src/tasks/runtime/a.py', 'def f():\n    from src.services import x\n    return x\n'),
        ('src/tasks/runtime/a.py', 'from src.clients.task_queue import enqueue\n'),
        ('src/tasks/runtime/a.py', 'from src.tasks.families_a import run\n'),
        ('src/tasks/runtime/a.py', 'from src.core.logging import get_logger\n'),
        # a service, trainer, exporter or bake-off module reaches no task module but the runtime
        ('src/services/jobs/a.py', 'from src.tasks.families_a import run\n'),
        ('docker/trainer/a.py', 'from src.tasks.families_a import run\n'),
        ('export/a.py', 'import src.tasks.app\n'),
        ('scripts/curation/bakeoff/a.py', 'from src.tasks.families_a import run\n'),
        # handlers go through services, not repositories
        ('src/routers/a.py', 'from src.db.repos import jobs\n'),
        ('src/routers/a.py', 'import src.db.repos.jobs\n'),
        # the Python frame engine is gone; nothing imports it
        ('src/services/curation/a.py', 'from frame_engine.engine import FrameEngine\n'),
        ('scripts/bench/a.py', 'import frame_engine.front\n'),
    ],
)
def test_the_control_plane_contracts_are_enforced(
    scratch_repo: ScratchRepo, path: str, source: str
) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo) == 1


@pytest.mark.parametrize(
    ('path', 'source'),
    [
        ('src/db/a.py', 'from sqlalchemy import select\nfrom src.config.database import X\n'),
        ('src/db/a.py', 'from src.domain.job_states import STATUSES\nfrom src.utils.q import r\n'),
        ('src/core/a.py', 'from src.db.session import project_tx\nfrom fastapi import Depends\n'),
        ('src/services/a.py', 'from src.db.repos import jobs\n'),
        ('src/routers/a.py', 'from src.db.session import project_tx\n'),
        ('src/tasks/a.py', 'from src.services.x import y\nfrom src.db import engine\n'),
        (
            'src/tasks/runtime/a.py',
            'from src.db.repos.jobs import claim\nfrom src.config import x\n',
        ),
        ('src/tasks/runtime/a.py', 'from src.domain import job_states\nfrom src.utils import q\n'),
        ('src/tasks/runtime/a.py', 'from src.tasks.runtime import job_task\nimport redis\n'),
        ('src/tasks/runtime/a.py', 'from . import heartbeat\n'),
        ('src/services/jobs/a.py', 'from src.tasks.runtime.job_task import JobTask\n'),
        ('docker/trainer/a.py', 'from src.tasks.runtime import gpu_app\n'),
        ('export/a.py', 'from src.tasks.runtime.gpu_app import make_app\n'),
        ('scripts/curation/bakeoff/a.py', 'from src.tasks.runtime import gpu_app\n'),
        ('scripts/db/a.py', 'from src.db import roles\n'),
        ('src/tasks/families_a.py', 'from src.tasks.runtime import x\nfrom src.tasks import app\n'),
    ],
)
def test_the_allowed_control_plane_directions_pass(
    scratch_repo: ScratchRepo, path: str, source: str
) -> None:
    scratch_repo.write(path, source)
    assert run(scratch_repo) == 0


def test_relative_imports_are_resolved(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/services/pkg/a.py', 'from ...routers import models\n')
    assert run(scratch_repo) == 1


def test_the_permanent_exception_passes_and_a_second_one_in_the_same_file_fails(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(_FACTORY, _FACTORY_SOURCE)
    assert run(scratch_repo) == 0
    scratch_repo.write(_FACTORY, _FACTORY_SOURCE + 'from src.services.other import o\n')
    assert run(scratch_repo) == 1


def test_the_exception_does_not_cover_another_file(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(_FACTORY, _FACTORY_SOURCE)
    scratch_repo.write('src/clients/other.py', _FACTORY_SOURCE)
    assert run(scratch_repo) == 1


def test_a_stale_exception_fails(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(_FACTORY, 'x = 1\n')
    assert run(scratch_repo) == 1


def test_a_syntax_error_in_a_scanned_file_fails_closed(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/services/a.py', 'def broken(:\n')
    assert run(scratch_repo) == 1


def test_only_the_harness_engine_stand_in_may_import_the_engine(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('docker/test/fake_other.py', 'from frame_engine.front import F\n')
    assert run(scratch_repo) == 1


# The Rust crate rule: plan 18a section 2.2, read from `cargo metadata --no-deps` output.
_METADATA = Path(__file__).parent / 'fixtures' / 'native_metadata.json'


def _metadata() -> dict:
    return json.loads(_METADATA.read_text(encoding='utf-8'))


def _add_dependency(metadata: dict, crate: str, dependency: str, kind: str | None = None) -> None:
    package = next(p for p in metadata['packages'] if p['name'] == crate)
    package['dependencies'].append(
        {'name': dependency, 'kind': kind, 'path': f'/w/engine/crates/{dependency}'}
    )


def test_the_fixture_workspace_follows_the_crate_table() -> None:
    assert guard.crate_violations(_metadata()) == []


@pytest.mark.parametrize(
    ('crate', 'dependency', 'kind'),
    [
        ('op_config', 'op_storage', None),
        ('op_storage', 'op_ingest', None),
        ('op_config', 'op_storage', 'dev'),
        ('op_media', 'op_storage', 'build'),
        ('frame_engine', 'op_media', None),
        ('op_media', 'frame_engine', None),
        ('libraw_sys', 'op_local_file', None),
        ('libraw_sys', 'op_config', 'build'),
    ],
)
def test_a_crate_dependency_outside_the_table_fails(
    crate: str, dependency: str, kind: str | None
) -> None:
    metadata = _metadata()
    _add_dependency(metadata, crate, dependency, kind)
    problems = guard.crate_violations(metadata)
    assert len(problems) == 1
    assert crate in problems[0]
    assert dependency in problems[0]


def test_a_dev_dependency_on_the_crate_itself_is_the_test_support_feature_not_a_layer_edge() -> (
    None
):
    # `x = { path = ".", features = ["test-support"] }` in [dev-dependencies]: the Cargo way to give a
    # crate's integration tests its own `test-support` items (https://doc.rust-lang.org/cargo/reference/features.html).
    metadata = _metadata()
    _add_dependency(metadata, 'op_storage', 'op_storage', 'dev')
    assert guard.crate_violations(metadata) == []


def test_a_normal_dependency_of_a_crate_on_itself_still_fails() -> None:
    metadata = _metadata()
    _add_dependency(metadata, 'op_storage', 'op_storage')
    assert len(guard.crate_violations(metadata)) == 1


def test_a_workspace_crate_without_a_table_row_fails() -> None:
    metadata = _metadata()
    metadata['packages'].append({'name': 'op_unlisted', 'dependencies': []})
    assert guard.crate_violations(metadata) == [
        'op_unlisted: a workspace crate with no row in CRATE_DEPENDENCIES'
    ]


def test_a_table_row_for_a_crate_that_is_not_in_the_workspace_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(guard.CRATE_DEPENDENCIES, 'op_gone', frozenset())
    assert guard.crate_violations(_metadata()) == [
        'op_gone: a row in CRATE_DEPENDENCIES for a crate that is not in the workspace'
    ]


def test_a_crate_named_in_another_rows_set_must_exist_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(guard.CRATE_DEPENDENCIES, 'op_config', frozenset({'op_gone'}))
    assert guard.crate_violations(_metadata()) == [
        'op_config -> op_gone: a crate in the allowed set that is not in the workspace'
    ]


def test_an_external_package_of_the_same_name_is_not_a_workspace_dependency() -> None:
    metadata = _metadata()
    package = next(p for p in metadata['packages'] if p['name'] == 'op_config')
    package['dependencies'].append({'name': 'op_storage', 'kind': None, 'path': None})
    assert guard.crate_violations(metadata) == []


def test_the_crate_rule_reads_a_metadata_file(tmp_path: Path) -> None:
    assert guard.main(['--crates', '--metadata', str(_METADATA)]) == 0
    metadata = _metadata()
    _add_dependency(metadata, 'op_config', 'op_storage')
    bad = tmp_path / 'metadata.json'
    bad.write_text(json.dumps(metadata), encoding='utf-8')
    assert guard.main(['--crates', '--metadata', str(bad)]) == 1


# The registry-crate rule: v0.8.0 plan section 4.2, read from full `cargo metadata` output.
def _external_metadata(
    tmp_path: Path, crates: dict[str, list[str]], edges: dict[str, list[str]] | None = None
) -> dict:
    """Metadata of a workspace of ``crates`` (name -> registry dependencies).

    ``edges`` adds resolve-graph edges (name -> names) for the transitive rule.
    """
    packages = []
    for name, deps in crates.items():
        manifest = tmp_path / name / 'Cargo.toml'
        manifest.parent.mkdir(parents=True, exist_ok=True)
        packages.append(
            {
                'name': name,
                'id': name,
                'source': None,
                'manifest_path': str(manifest),
                'dependencies': [{'name': d, 'kind': None} for d in deps],
            }
        )
    registry = {d for deps in crates.values() for d in deps} | {
        d for ds in (edges or {}).values() for d in ds
    }
    packages.extend(
        {'name': d, 'id': d, 'source': 'registry+x', 'dependencies': []}
        for d in registry - crates.keys()
    )
    graph = {name: list(deps) for name, deps in crates.items()}
    for name, more in (edges or {}).items():
        graph.setdefault(name, []).extend(more)
    nodes = [
        {'id': name, 'deps': [{'pkg': d, 'dep_kinds': [{'kind': None}]} for d in sorted(set(ds))]}
        for name, ds in graph.items()
    ] + [{'id': d, 'deps': []} for d in registry - graph.keys()]
    return {'packages': packages, 'resolve': {'nodes': nodes}}


def test_a_failed_cargo_metadata_says_what_cargo_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CI runner with an empty registry: the hook ended in a traceback that hid cargo's own message."""
    cargo = tmp_path / '.cargo' / 'bin' / 'cargo'
    cargo.parent.mkdir(parents=True)
    cargo.write_text(
        '#!/bin/sh\necho "error: failed to download from the registry" >&2\nexit 101\n'
    )
    cargo.chmod(0o755)
    monkeypatch.setenv('HOME', str(tmp_path))
    with pytest.raises(SystemExit) as stopped:
        guard.run_externals_rule(tmp_path, None)
    assert 'failed to download from the registry' in str(stopped.value)
    assert '--locked --offline' in str(stopped.value)


@pytest.fixture
def _no_external_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, 'EXTERNAL_EXCEPTIONS', {})


@pytest.mark.usefixtures('_no_external_exceptions')
def test_the_allowed_externals_pass(tmp_path: Path) -> None:
    metadata = _external_metadata(
        tmp_path,
        {
            'gpu_runtime': ['cudakit', 'safetensors'],
            'gpu_nn': ['cudakit'],
            'gpu_frame': ['cudakit'],
            'gpu_sched': ['tokio'],
            'gpu_parity': [],
            'yolors': [],
            'frame_engine': ['tonic', 'axum', 'prost'],
            'op_segment': ['cudarc'],
            'xtask': ['cudakit-build', 'cudakit'],
            # The crates that open a library at run time (nvJPEG, NVDEC, TensorRT).
            'gpu_trt': ['libloading', 'thiserror', 'tracing'],
            'gpu_video': ['libloading', 'cudakit'],
        },
    )
    assert guard.external_violations(metadata) == []


@pytest.mark.usefixtures('_no_external_exceptions')
@pytest.mark.parametrize(
    ('crate', 'dependency'),
    [
        ('yolors', 'cudarc'),
        ('vit_rs', 'cudakit'),
        ('gpu_sched', 'tonic'),
        ('gpu_parity', 'cudakit'),
        ('gpu_runtime', 'cudarc'),
        ('gpu_nn', 'axum'),
        ('op_media', 'cudakit'),
        ('faces_rs', 'prost'),
        ('ppocr_rs', 'libloading'),
        # Among the gpu_* crates only those that open a library at run time name libloading.
        ('gpu_nn', 'libloading'),
        ('gpu_runtime', 'libloading'),
        # gpu_trt takes raw stream and device addresses; it never names the CUDA binding.
        ('gpu_trt', 'cudakit'),
        ('gpu_sched', 'tonic-prost'),
        # The offline kernel toolchain is the xtask's alone.
        ('gpu_nn', 'cudakit-build'),
        ('frame_engine', 'cudakit-build'),
        # The xtask reaches libnvrtc through cudakit, never through upstream cudarc.
        ('xtask', 'cudarc'),
        # No crate is a Rust PostgreSQL client.
        ('op_media', 'tokio-postgres'),
        ('op_ingest', 'tokio-postgres-rustls'),
        ('op_api', 'deadpool-postgres'),
    ],
)
def test_a_planted_external_dependency_fails(tmp_path: Path, crate: str, dependency: str) -> None:
    problems = guard.external_violations(_external_metadata(tmp_path, {crate: [dependency]}))
    assert len(problems) == 1
    assert problems[0].startswith(f'{crate} -> {dependency}:')


@pytest.mark.usefixtures('_no_external_exceptions')
def test_a_dev_dependency_does_not_count(tmp_path: Path) -> None:
    metadata = _external_metadata(tmp_path, {'gpu_sched': ['tonic']})
    metadata['packages'][0]['dependencies'][0]['kind'] = 'dev'
    metadata['resolve']['nodes'][0]['deps'][0]['dep_kinds'] = [{'kind': 'dev'}]
    assert guard.external_violations(metadata) == []


@pytest.mark.usefixtures('_no_external_exceptions')
def test_a_cuda_free_crate_is_checked_transitively(tmp_path: Path) -> None:
    metadata = _external_metadata(tmp_path, {'gpu_sched': ['helper']}, edges={'helper': ['tonic']})
    assert guard.external_violations(metadata) == [
        'gpu_sched -> tonic: a CUDA-free crate pulls in a server or CUDA crate'
    ]


@pytest.mark.usefixtures('_no_external_exceptions')
def test_extern_c_in_a_family_crate_fails(tmp_path: Path) -> None:
    metadata = _external_metadata(tmp_path, {'yolors': [], 'gpu_nn': []})
    src = tmp_path / 'yolors' / 'src'
    src.mkdir()
    (src / 'lib.rs').write_text('unsafe extern "C" { fn f(); }\n', encoding='utf-8')
    (tmp_path / 'gpu_nn' / 'lib.rs').write_text('extern "C" fn g() {}\n', encoding='utf-8')
    problems = guard.external_violations(metadata)
    assert len(problems) == 1
    assert problems[0].startswith('yolors: src/lib.rs declares extern "C"')


def test_an_external_exception_covers_its_dependency_and_goes_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard, 'EXTERNAL_EXCEPTIONS', {('gpu_nn', 'axum'): 'a test'})
    assert guard.external_violations(_external_metadata(tmp_path, {'gpu_nn': ['axum']})) == []
    assert guard.external_violations(_external_metadata(tmp_path, {'gpu_nn': []})) == [
        'gpu_nn -> axum: stale exception, the dependency is gone (delete it from EXTERNAL_EXCEPTIONS)'
    ]


def test_the_externals_rule_reads_a_metadata_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard, 'EXTERNAL_EXCEPTIONS', {})
    good = tmp_path / 'good.json'
    good.write_text(json.dumps(_external_metadata(tmp_path, {'gpu_nn': ['cudakit']})), 'utf-8')
    assert guard.main(['--crate-externals', '--metadata', str(good)]) == 0
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps(_external_metadata(tmp_path, {'yolors': ['cudarc']})), 'utf-8')
    assert guard.main(['--crate-externals', '--metadata', str(bad)]) == 1


# The v0.8.0 rows (plan section 4.2): family-to-family edges and the generic leaves.
def _planned_metadata(crate: str, dependency: str) -> dict:
    names = {crate, dependency, *guard.CRATE_DEPENDENCIES}
    packages = [{'name': n, 'dependencies': []} for n in sorted(names)]
    next(p for p in packages if p['name'] == crate)['dependencies'].append(
        {'name': dependency, 'kind': None, 'path': f'/w/engine/crates/{dependency}'}
    )
    return {'packages': packages}


@pytest.mark.parametrize(
    ('crate', 'dependency'),
    [
        ('yolors', 'vit_rs'),
        ('faces_rs', 'ppocr_rs'),
        ('vit_rs', 'yolors'),
        ('gpu_sched', 'gpu_runtime'),
        ('gpu_nn', 'gpu_sched'),
        ('gpu_runtime', 'gpu_nn'),
        ('gpu_parity', 'gpu_sched'),
        ('yolors', 'gpu_trt'),
        ('gpu_trt', 'gpu_nn'),
        ('gpu_trt', 'frame_engine'),
        ('frame_engine', 'op_segment'),
    ],
)
def test_a_planted_edge_between_the_new_crates_fails(crate: str, dependency: str) -> None:
    problems = guard.crate_violations(_planned_metadata(crate, dependency))
    assert any(p.startswith(f'{crate} -> {dependency}:') for p in problems)


def test_the_allowed_edges_between_the_new_crates_pass() -> None:
    for crate, dependency in [
        ('yolors', 'gpu_runtime'),
        ('vit_rs', 'gpu_nn'),
        ('gpu_runtime', 'gpu_sched'),
        ('gpu_nn', 'gpu_kernels_ptx_sm80'),
        ('gpu_nn', 'gpu_runtime'),
        ('frame_engine', 'yolors'),
        ('gpu_trt', 'gpu_runtime'),
        ('frame_engine', 'gpu_trt'),
    ]:
        problems = guard.crate_violations(_planned_metadata(crate, dependency))
        assert not any(' -> ' in p and 'not an allowed' in p for p in problems), problems


def test_gpu_trt_is_a_workspace_crate_with_its_row() -> None:
    assert 'gpu_trt' not in guard.PLANNED_CRATES
    assert guard.CRATE_DEPENDENCIES['gpu_trt'] == frozenset({'gpu_runtime', 'gpu_ctx_gate'})
