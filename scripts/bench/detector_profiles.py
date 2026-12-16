"""Create and activate the ingest profile of one, two or three detectors for a project.

    detector_profiles.py --api-url http://127.0.0.1:4603 --project SLUG MODEL_A [MODEL_B] [MODEL_C]

The first model is the main detector. The profile is named ``bench-<n>det``; a route's refusal (for
example a name that exists already) stops the script with the server's answer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from src.config.curation import CURATION_PREFIX


if TYPE_CHECKING:
    from collections.abc import Sequence

PREFIX = CURATION_PREFIX
MAX_DETECTORS = 3
TIMEOUT_S = 60.0


def parse_models(specs: Sequence[str]) -> list[dict[str, Any]]:
    """The ``detectors`` list of the profile body for the model names given."""
    if not 1 <= len(specs) <= MAX_DETECTORS:
        raise ValueError(f'give 1 to {MAX_DETECTORS} models, got {len(specs)}')
    return [{'model': model} for model in specs]


def setup_profile(client: httpx.Client, api_url: str, project: str, specs: Sequence[str]) -> str:
    """Create ``bench-<n>det`` and activate it; returns the profile name.

    Raises ``httpx.HTTPStatusError`` with the server's refusal when a route refuses.
    """
    detectors = parse_models(specs)
    name = f'bench-{len(detectors)}det'
    base = f'{api_url}{PREFIX}/projects/{project}/ingest_profiles'
    created = client.post(
        base,
        json={
            'name': name,
            'description': f'{len(detectors)} detector(s) for a bench row',
            'body': {'detectors': detectors},
        },
    )
    created.raise_for_status()
    client.post(f'{base}/{name}/activate', json={}).raise_for_status()
    return name


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--api-url', required=True)
    api_auth.add_api_key_argument(parser)
    parser.add_argument('--project', required=True)
    parser.add_argument('models', nargs='+', metavar='MODEL')
    ns = parser.parse_args(argv)
    with httpx.Client(headers=api_auth.headers_for(ns.api_url, ns), timeout=TIMEOUT_S) as client:
        print(setup_profile(client, ns.api_url, ns.project, ns.models))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
