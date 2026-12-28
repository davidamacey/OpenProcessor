"""nd:P1 tier 2: push the constructed set through a live stack and read the vectors back.

Needs an isolated stack (project ``op-nd-t2``: the frame engine with the frame engine; see the note, section 7).
It runs the live GPU decode, the frame engine, over gRPC (``--grpc``, its address; a plan of
``embed_frame`` only gives ``whole_embedding``, the vector the curation ingest stores), in family
order, originals of a chunk first; files the engine declines (status not ``ok``, for example PNG) are
recorded with their status and left without a vector.

It stops at ``--deadline-s`` after finishing the chunk in hand, so only complete families are kept.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from scripts.research.near_dup import sweep
from src.config.engine_client import engine_headers


CHUNK_FAMILIES = 100


def chunk_order(rows: list[dict]) -> list[list[int]]:
    """Row indices per chunk of ``CHUNK_FAMILIES`` families: the originals first, then their copies."""
    n_fam = 1 + max(r['family'] for r in rows)
    chunks = []
    for lo in range(0, n_fam, CHUNK_FAMILIES):
        fams = range(lo, min(lo + CHUNK_FAMILIES, n_fam))
        idx = [i for i, r in enumerate(rows) if r['family'] in fams]
        chunks.append(sorted(idx, key=lambda i: (rows[i]['transform'] != 'orig', i)))
    return chunks


def ingest_pe(
    grpc_url: str, rows: list[dict], deadline: float
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    import tritonclient.grpc as grpcclient

    from src.config.settings import ServedModels
    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire

    client = grpcclient.InferenceServerClient(grpc_url)
    plan = wire.EnginePlan(
        branches=('embed_frame',), embed=wire.EmbedSpec(ServedModels.PE_IMAGE_MODEL, 336)
    ).to_json()
    vec = np.zeros((len(rows), 1024), dtype=np.float32)
    have = np.zeros(len(rows), dtype=bool)
    statuses: dict[str, int] = {}
    for chunk in chunk_order(rows):
        if time.time() > deadline:
            break
        for i in chunk:
            inputs = []
            for name, value in (
                (wire.IMAGE, Path(rows[i]['path']).read_bytes()),
                (wire.PLAN, plan.encode()),
            ):
                inp = grpcclient.InferInput(name, [1], 'BYTES')
                inp.set_data_from_numpy(np.array([value], dtype=np.object_))
                inputs.append(inp)
            try:
                res = client.infer(
                    wire.MODEL_NAME, inputs, client_timeout=300, headers=engine_headers()
                )
            except grpcclient.InferenceServerException:
                statuses['error'] = statuses.get('error', 0) + 1
                continue
            st = res.as_numpy(engine_out.STATUS)[0].decode()
            statuses[st] = statuses.get(st, 0) + 1
            if st == 'ok':
                v = res.as_numpy(engine_out.WHOLE_EMBEDDING).astype(np.float32)
                vec[i] = v / np.linalg.norm(v)
                have[i] = True
    return vec, have, statuses


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='output prefix')
    ap.add_argument('--grpc', default='127.0.0.1:14613', help='the frame engine gRPC address')
    ap.add_argument(
        '--deadline-s',
        type=float,
        required=True,
        help='stop starting new chunks after this many seconds',
    )
    args = ap.parse_args(argv)
    rows = sweep.pool_from_manifest(json.loads(args.manifest.read_text()))
    deadline = time.time() + args.deadline_s
    t0 = time.time()
    vec, have, statuses = ingest_pe(args.grpc, rows, deadline)
    np.save(args.out.with_suffix('.npy'), vec)
    args.out.with_suffix('.meta.json').write_text(
        json.dumps(
            {
                'have': np.flatnonzero(have).tolist(),
                'statuses': statuses,
                'seconds': time.time() - t0,
            }
        )
    )
    sys.stdout.write(f'pe: {int(have.sum())} vectors in {time.time() - t0:.0f} s\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
