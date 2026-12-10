"""evidence.py: the plan's evidence block, collected through one runner a test feeds with recorded output."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from scripts.research.bench3 import evidence, run_hold


if TYPE_CHECKING:
    from pathlib import Path


class Runner:
    def __init__(self, outputs: dict[str, str]) -> None:
        self.outputs = outputs
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> str:
        self.calls.append(argv)
        for key, text in self.outputs.items():
            if key in ' '.join(argv):
                return text
        raise AssertionError(f'unexpected command {argv}')


OUT = {
    'name,driver_version': 'NVIDIA RTX A6000, 620.70.10\n',
    'compute_cap': '8.6\n',
    ' -q': 'CUDA Version                              : 13.5\n',
    'image inspect --format {{json .RepoDigests}}|{{.Id}} davidamacey': '["davidamacey/x@sha256:'
    + 'ab' * 32
    + '"]|sha256:id1\n',
    'image inspect --format {{json .RepoDigests}}|{{.Id}} opbench': '[]|sha256:id2\n',
    'docker ps': 'opbench-c-frame-engine-1\n',
    'docker inspect': json.dumps(
        ['OP_FRAME_ENGINE_WORKERS=16', 'OP_POSTGRES_PASSWORD=x', 'PATH=/bin', 'API_KEY_WORKERS=1']
    )
    + '\n',
    'rev-parse': 'abc123\n',
}


def test_gpu_facts_come_from_nvidia_smi() -> None:
    facts = evidence.gpu_facts(Runner(OUT), 0)
    assert facts == {
        'gpu_name': 'NVIDIA RTX A6000',
        'driver': '620.70.10',
        'cuda': '13.5',
        'gpu_sm': '8.6',
    }


def test_a_pulled_image_is_recorded_by_digest_and_a_local_one_by_image_id() -> None:
    run = Runner(OUT)
    assert evidence.image_digest(run, 'davidamacey/x:0.7.0') == 'davidamacey/x@sha256:' + 'ab' * 32
    assert evidence.image_digest(run, 'opbench-a/api:baseline') == 'local:sha256:id2'


def test_tuning_keeps_workers_and_limits_and_drops_secrets_and_the_rest() -> None:
    found = evidence.tuning(Runner(OUT), 'opbench-c')
    assert found == {'opbench-c-frame-engine-1:OP_FRAME_ENGINE_WORKERS': '16'}


def test_collect_has_every_key_the_plan_requires(tmp_path: Path) -> None:
    manifest = tmp_path / 'm.json'
    manifest.write_bytes(b'{}')
    doc = evidence.collect(
        Runner(OUT),
        gpu_index=0,
        images={'C': ['opbench-c/api:abc'], 'B': ['davidamacey/x:0.7.0']},
        worktrees={'C': tmp_path},
        manifests={'C': manifest},
    )
    assert not [k for k in run_hold.REQUIRED_EVIDENCE if not doc.get(k)]
    assert doc['commits'] == {'C': 'abc123'}
    assert doc['models_manifest_sha256'] == {'C': hashlib.sha256(b'{}').hexdigest()}
    digests = doc['image_digests']
    assert isinstance(digests, dict)
    assert set(digests) == {'B', 'C'}


def test_a_missing_cuda_line_is_an_error() -> None:
    bad = {**OUT, ' -q': 'nothing here\n'}
    with pytest.raises(RuntimeError, match='CUDA'):
        evidence.gpu_facts(Runner(bad), 0)
