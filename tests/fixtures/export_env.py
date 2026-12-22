"""The model-export handler on fakes: the conversion stands in for ``export_worker.build_model`` and the
engine load is recorded. The real conversion and placement are in ``tests/export/test_native_export_job.py``.

Imported by name into ``tests/models/conftest.py``."""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fixtures.job_rows import deployment_session, new_job, sql

from src.db.engine import get_sync_engine
from src.db.repos import jobs as repo, model_uploads
from src.domain.job_failure import JobFailedError
from src.services.models.native_export import ConvertedModel


# The export scripts and their handler import each other by bare name.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

_NAMES = itertools.count(1)
CONVERTED = ConvertedModel('yolo26', ('car', 'bus'), 640, 'detect')


@dataclass
class ExportEnv:
    models_dir: Path
    loads: list[str]
    builds: list[str] = field(default_factory=list)
    refuse: str | None = None
    crash: str | None = None
    cancel_during_build: bool = False
    load_ok: bool = True
    load_message: str = 'Load refused: no engine for it'
    converted: ConvertedModel = CONVERTED
    running: Any = None

    def start_job(
        self,
        *,
        name: str | None = None,
        auto_load: bool = True,
        purpose: str | None = None,
        source_sha256: str | None = None,
    ) -> repo.JobRow:
        engine = get_sync_engine()
        name = name or f'car{next(_NAMES)}'
        params = {
            'source_file': str(self.models_dir / f'{name}.pt'),
            'triton_name': name,
            'model_name': name,
            'max_batch': 16,
            'auto_load': auto_load,
        }
        (self.models_dir / f'{name}.pt').write_bytes(b'weights')
        with deployment_session(engine) as session:
            model_uploads.add_model_version(
                session,
                name=name,
                labels=[],
                family='yolo',
                artifact_storage_key=f'models/pytorch_models/{name}.pt',
                created_by='test',
                purpose=purpose,
                source_sha256=source_sha256,
            )
            return repo.insert_queued(
                session,
                new_job(
                    None,
                    'model_export',
                    queue='gpu_export',
                    scope=name,
                    exclusive_group='model_export',
                    params=params,
                ),
            ).job

    def run(self, job: repo.JobRow) -> None:
        from export_tasks import export_model

        from src.config.job_kinds import KINDS
        from src.tasks.runtime.job_task import run_job

        self.running = job.id
        run_job(KINDS['model_export'], export_model, {}, str(job.id))

    def job_row(self, pg: Any, job: repo.JobRow) -> tuple[Any, ...]:
        [row] = sql(
            pg, 'SELECT status, error_code, error_message, result FROM jobs WHERE id = %s', job.id
        )
        return row


@pytest.fixture
def export_env(
    pg: Any, job_env: Any, wakes: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> ExportEnv:
    import export_tasks
    from export_worker import BuiltModel

    from src.services.models.engine_build import EngineBuild

    models_dir = tmp_path / 'models'
    models_dir.mkdir()
    env = ExportEnv(models_dir=models_dir, loads=[])

    async def build(
        job: dict[str, Any], _models: Path, *, cancelled: Any, on_stage: Any, build_engines: Any
    ) -> Any:
        env.builds.append(str(job['triton_name']))
        await on_stage('validating')
        await on_stage('exporting')
        if env.refuse is not None:
            raise JobFailedError('model_refused', env.refuse)
        if env.crash is not None:
            raise RuntimeError(env.crash)
        if env.cancel_during_build:
            with deployment_session(get_sync_engine()) as session:
                repo.cancel(session, env.running, 'test')
            return None
        return BuiltModel(1, env.converted, EngineBuild())

    async def load(name: str) -> tuple[bool, str]:
        env.loads.append(name)
        return env.load_ok, ('loaded' if env.load_ok else env.load_message)

    monkeypatch.setattr(export_tasks, 'build_model', build)
    monkeypatch.setattr(export_tasks, '_load', load)
    return env
