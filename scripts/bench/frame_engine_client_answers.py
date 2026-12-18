#!/usr/bin/env python3
"""What the Python client reads for each photo of a list, for the Rust client to be held to
(plan 18a, R1e, "owed to the sweep").

Sends every photo of ``--list`` to the engine at ``--url`` with the plan ``ingest_engine_plan``
builds (the default policy: detect, the frame vector, a vector and a JPEG for every box), through
the API's own client (``src.clients.frame_engine.process``), and writes one JSON object per line
to ``--out``: a header with the plan text, then ``{"path": ..., "expected": ...}`` where
``expected`` is the shape of ``engine/crates/op_engine_client/tests/goldens/answers.json``
(``summarise`` below). The ignored test ``native_engine`` of
``op_engine_client`` replays the list through the Rust client and compares field by field.

Before the first photo it loads every model of the plan the engine does not serve (the engine's own load,
as the product does before a photo, ``engine_inference.plan_models``): a stack on a small card preloads no crop
encoder, and a branch the engine answers with an error carries no output to compare. A decoded photo with a
branch that did not run is written as an error line and the script exits 1, so the Rust test never runs against a
file that leaves a branch out.

Run it in a GPU hold, against the engine the Rust client is run against, one photo in flight so
that the model server's batch composition does not move a vector:
``CUDA_VISIBLE_DEVICES`` is the engine's business, not this script's. The photo list is one path
per line (``#`` starts a comment), as ``op-fe-loadgen`` reads it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def _paths(list_path: Path) -> list[Path]:
    lines = (line.strip() for line in list_path.read_text(encoding='utf-8').splitlines())
    return [Path(line) for line in lines if line and not line.startswith('#')]


PLAN_STAGES = ('detect', 'embed_frame', 'embed_crops')
"""The workspace stages the plan runs: detect, the frame vector and a vector for every box."""


def engine_service(profile: Any) -> Any:
    """What ``ingest_engine_plan`` reads of an ingest service: the profile, the default policy and the
    recipe of a workspace that runs :data:`PLAN_STAGES` with the PE encoders.

    The encoders of a recipe follow the bound project's kind and the script binds none, so the recipe is built
    with a workspace record bound that has no database behind it (``new_project_record``): unbound, the build
    raised ``ProjectNotBoundError`` before the first photo (round RR4, tier rust-stack)."""
    from src.config.curation_accessors import base_curation_config
    from src.config.project_context import bind_project
    from src.config.projects import new_project_record
    from src.domain.processing_choice import resolve_choice
    from src.services.curation.ingest_policy import IngestPolicy
    from src.services.curation.ingest_recipe import curation_recipe

    choice = resolve_choice('workspace', stages=PLAN_STAGES, allowed=frozenset())
    with bind_project(new_project_record('r1e-answers', base_curation_config())):
        recipe = curation_recipe(None, choice)
    return SimpleNamespace(
        profile=profile,
        policy=IngestPolicy(),
        later_profiles=(),
        suppression={},
        recipe=recipe,
    )


async def load_plan_models(control: Any, plan: Any) -> list[str]:
    """Load each model of ``plan`` that ``control`` (an ``EngineControl`` on the engine) does not report
    ready; the names loaded. A load the engine refuses raises."""
    from src.services.engine_inference import plan_models

    loaded: list[str] = []
    for name in dict.fromkeys(plan_models(plan)):
        if not await control.is_ready(name):
            await control.load(name)
            loaded.append(name)
    return loaded


def unfinished_branches(answer: Any) -> str:
    """The branches of a decoded ``answer`` that did not run (``name=state reason``), or ``''``.

    A photo the engine did not decode keeps its status, which the Rust test compares; a decoded photo with a
    branch that did not run has nothing to compare for that branch."""
    if answer.status != 'ok':
        return ''
    return ', '.join(
        f'{name}={state} {reason}'.strip()
        for name, (state, reason) in sorted(answer.branches.items())
        if state != 'ok'
    )


def summarise(answer: Any, engine_out: Any) -> dict[str, Any]:
    """What the Python client read (an ``EngineAnswer``) as the fields the Rust parser is held to:
    the status, the route, the branch states, and each output's datatype, shape and bytes."""
    outputs: dict[str, Any] = {}
    for name, value in answer.outputs.items():
        if engine_out.OUTPUT_DATATYPES[name] == 'BYTES':
            items = [bytes(v) for v in (value if isinstance(value, list) else value.reshape(-1))]
            outputs[name] = {'items_hex': [i.hex() for i in items]}
        else:
            outputs[name] = {
                'datatype': engine_out.OUTPUT_DATATYPES[name],
                'shape': list(value.shape),
                'hex': value.tobytes().hex(),
            }
    return {
        'status': answer.status,
        'decode_route': answer.decode_route,
        'branches': {k: list(v) for k, v in sorted(answer.branches.items())},
        'ok': answer.ok,
        'outputs': outputs,
    }


async def run(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT))
    os.environ['OP_FRAME_ENGINE_URL'] = args.url
    from src.clients import frame_engine
    from src.clients.engine_control import EngineControl
    from src.config import DetectionProfile
    from src.domain import frame_engine_outputs as engine_out
    from src.services.curation import ingest_gpu_decode

    profile = DetectionProfile(
        name='sweep',
        detector_model=args.detector,
        input_size=args.input_size,
        letterbox_fill=(args.fill,) * 3,
    )
    plan = ingest_gpu_decode.ingest_engine_plan(engine_service(profile))
    loaded = await load_plan_models(EngineControl(args.url), plan)
    sys.stdout.write(f'loaded before the first photo: {", ".join(loaded) or "none"}\n')
    pool = await frame_engine.open_pool(pool_size=1, max_concurrent=1)
    failed = 0
    with args.out.open('w', encoding='utf-8') as out:
        header: dict[str, Any] = {
            'plan': plan.to_json(),
            'detector': args.detector,
            'input_size': args.input_size,
            'fill': args.fill,
        }
        out.write(json.dumps(header) + '\n')
        for path in _paths(args.list):
            try:
                answer = await frame_engine.process(pool, path.read_bytes(), plan)
            except frame_engine.EngineCallError as exc:
                failed += 1
                out.write(json.dumps({'path': str(path), 'error': str(exc)}) + '\n')
                continue
            unfinished = unfinished_branches(answer)
            if unfinished:
                failed += 1
                out.write(
                    json.dumps({'path': str(path), 'error': f'branches not ok: {unfinished}'})
                    + '\n'
                )
                continue
            out.write(
                json.dumps({'path': str(path), 'expected': summarise(answer, engine_out)}) + '\n'
            )
    await pool.close()
    sys.stdout.write(f'{failed} photos without an answer; wrote {args.out}\n')
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='the engine, host:port')
    parser.add_argument('--list', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--detector', required=True, help="the detector's model name")
    parser.add_argument('--input-size', type=int, default=640)
    parser.add_argument('--fill', type=int, default=114)
    return asyncio.run(run(parser.parse_args(argv)))


if __name__ == '__main__':
    raise SystemExit(main())
