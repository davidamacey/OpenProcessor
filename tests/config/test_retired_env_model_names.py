"""The Triton-era setting names are refused at start (v0.8.0: the frame engine serves the models).

Every name below was read by the Triton stack. Each is a clean break with no alias: the Python guard,
the shell list the installer sources and the contract the Rust server embeds all carry them, and a
test keeps the three equal.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from src.config.retired_env import RETIRED_ENV, reject_retired_env


ROOT = Path(__file__).resolve().parents[2]

RENAMED = {
    'OP_TRITON_PRELOAD': 'OP_MODEL_PRELOAD',
    'OP_TRITON_ON_DEMAND': 'OP_MODEL_ON_DEMAND',
    'OP_TRITON_IDLE_UNLOAD_S': 'OP_MODEL_IDLE_UNLOAD_S',
    'OP_TRITON_MODEL_REPO': 'OP_MODEL_REPO',
    'TRITON_GPU_ID': 'FRAME_ENGINE_GPU_ID',
    'PUBLIC_TRITON_API_URL': 'PUBLIC_API_URL',
    'OP_HOME_TRITON_MEM_RESERVATION': 'OP_HOME_ENGINE_MEM_RESERVATION',
    'OP_IDENTITY_TEXT_MAX_MODE': 'OP_PLATE_TEXT_MAX_MODE',
    'OP_INGEST_PRIMARY_IDENTITY_TEXT': 'OP_INGEST_PRIMARY_PLATE_TEXT',
    'OP_INGEST_SECONDARY_IDENTITY_TEXT': 'OP_INGEST_SECONDARY_PLATE_TEXT',
    'OP_REGION_DETECTION_IDENTITY_TEXT': 'OP_REGION_DETECTION_PLATE_TEXT',
}
REMOVED = (
    'TRITON_URL',
    'TRITON_METRICS_URL',
    'OP_TRITON_HTTP_URL',
    'OP_TRITON_IMAGE',
    'TRITON_HTTP_PORT',
    'TRITON_GRPC_PORT',
    'TRITON_METRICS_PORT',
)


@pytest.mark.parametrize(('old', 'new'), sorted(RENAMED.items()))
def test_a_renamed_name_is_refused_naming_its_replacement(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert RETIRED_ENV[old] == new
    monkeypatch.setenv(old, 'x')
    with pytest.raises(RuntimeError, match=f'{old} was renamed to {new}'):
        reject_retired_env()


@pytest.mark.parametrize('old', REMOVED)
def test_a_removed_name_is_refused_and_says_what_replaces_it(
    old: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert RETIRED_ENV[old].startswith('removed:')
    monkeypatch.setenv(old, 'x')
    with pytest.raises(RuntimeError, match=f'{old} was removed'):
        reject_retired_env()


def test_the_contract_the_rust_server_reads_lists_them() -> None:
    listed = {
        r['name']: r['was']
        for r in json.loads((ROOT / 'contracts/json/retired_env.json').read_text())['retired']
    }
    for name in (*RENAMED, *REMOVED):
        assert name in listed


def test_the_installer_list_is_the_same_set() -> None:
    script = (
        f'source {ROOT}/scripts/lib/retired_env.sh; '
        'for e in "${RETIRED_RENAMED_ENV[@]}" "${RETIRED_REMOVED_ENV[@]}"; do echo "${e%%|*}"; done'
    )
    done = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, check=True, timeout=30
    )
    names = set(done.stdout.split())
    for name in (*RENAMED, *REMOVED):
        assert name in names, name
