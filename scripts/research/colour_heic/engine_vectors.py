"""Run R6: whole-frame vectors from the Rust engine, by file key, for the folders of make_twins.py.

Needs the repo environment, a running engine that mounts --root as a source root, and the photo
path front (``OP_PHOTO_PATH_URL``). Writes ``<out>/<arm>.npy`` (n x d, float32) and
``<out>/names.txt`` (the shared sorted file names, public COCO names only).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.clients import frame_engine
from src.clients.pe_encoder import PE_IMAGE_MODEL, PE_SIZE
from src.clients.photo_path import PhotoPathClient
from src.clients.photo_path_errors import PhotoPathError
from src.clients.photo_path_keys import file_key
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.utils.task_group import run_all


if TYPE_CHECKING:
    from src.clients.model_pool import AsyncModelPool

ARMS = ('srgb', 'on', 'off')
PLAN = wire.EnginePlan(
    branches=('embed_frame',), embed=wire.EmbedSpec(model=PE_IMAGE_MODEL, size=PE_SIZE)
)


async def arm_vectors(
    pool: AsyncModelPool, front: PhotoPathClient, folder: Path, names: list[str]
) -> np.ndarray:
    """One vector per name; any photo the front or the engine refuses stops the run."""
    keys = [file_key(str(folder / n)) for n in names]
    contents: list[ContentRef] = []
    for c in await front.fingerprint(keys):
        if isinstance(c, PhotoPathError):
            raise RuntimeError(f'front refused a photo: {c}')
        contents.append(c)
    sem = asyncio.Semaphore(4)

    async def one(key: str, content: ContentRef) -> np.ndarray:
        async with sem:
            answer = await frame_engine.process(pool, PhotoFile(key, content), PLAN)
        if not answer.ok:
            raise RuntimeError(f'engine answer {answer.status} for {key}')
        return np.asarray(answer.outputs[engine_out.WHOLE_EMBEDDING], np.float32).reshape(-1)

    rows = await run_all([one(k, c) for k, c in zip(keys, contents, strict=True)])
    return np.stack(rows)


async def main_async(root: Path, out: Path, front_url: str) -> None:
    names = sorted(p.name for p in (root / 'srgb').iterdir())
    out.mkdir(parents=True, exist_ok=True)
    (out / 'names.txt').write_text('\n'.join(names) + '\n')
    pool = await frame_engine.open_pool(pool_size=2, max_concurrent=4)
    front = PhotoPathClient(front_url)
    try:
        for arm in ARMS:
            np.save(out / f'{arm}.npy', await arm_vectors(pool, front, root / arm, names))
            print(f'{arm}: {len(names)} vectors')
    finally:
        await pool.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--front-url', required=True, help='the OP_PHOTO_PATH_URL value')
    args = ap.parse_args()
    asyncio.run(main_async(args.root, args.out, args.front_url))


if __name__ == '__main__':
    main()
