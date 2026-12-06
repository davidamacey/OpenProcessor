"""Render the Helm chart with the `helm` binary, for the chart tests.

Docs: https://helm.sh/docs/helm/helm_template/ (render locally, no cluster);
https://helm.sh/docs/topics/charts/ (chart layout).
"""

from __future__ import annotations

import functools
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
CHART = REPO_ROOT / 'deploy' / 'helm' / 'openprocessor'
HELM = shutil.which('helm')


@functools.lru_cache(maxsize=16)
def _render(sets: tuple[str, ...]) -> tuple[dict[str, Any], ...]:
    assert HELM, 'helm is not installed'
    args = [HELM, 'template', 'op', str(CHART), '--namespace', 'ops']
    for item in sets:
        args += ['--set', item]
    out = subprocess.run(args, check=True, capture_output=True, text=True, timeout=120).stdout
    return tuple(doc for doc in yaml.safe_load_all(out) if doc)


def render(*sets: str) -> list[dict[str, Any]]:
    """Every object of the chart rendered with `--set` overrides (`key=value`)."""
    return list(_render(tuple(sets)))


def of_kind(docs: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [d for d in docs if d['kind'] == kind]


def named(docs: list[dict[str, Any]], kind: str, name: str) -> dict[str, Any]:
    (found,) = [d for d in docs if d['kind'] == kind and d['metadata']['name'] == name]
    return found


def pod_spec(workload: dict[str, Any]) -> dict[str, Any]:
    spec: dict[str, Any] = workload['spec']['template']['spec']
    return spec
