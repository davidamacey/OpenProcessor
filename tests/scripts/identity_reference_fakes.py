"""Stored face extractions and curated files for the identity-reference tests."""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from pathlib import Path


OWN_BOX = [0.1, 0.1, 0.3, 0.3]
OTHER_BOX = [0.6, 0.1, 0.8, 0.3]
OWN_TUPLE = (0.1, 0.1, 0.3, 0.3)  # OWN_BOX as a Reference box
OWN = [1.0, 0.0, 0.0, 0.0]
OTHER = [0.0, 1.0, 0.0, 0.0]


def extraction(
    tmp_path: Path, images: list[tuple[str, str, list[tuple[list[float], list[float]]]]]
) -> Path:
    """A stored extraction: each image is ``(commons path, identity, [(box, embedding), ...])``."""
    rows = [(i, box, emb) for i, (_, _, faces) in enumerate(images) for box, emb in faces]
    npz = tmp_path / 'set.npz'
    np.savez(
        npz,
        files=np.array([path for path, _, _ in images]),
        identity=np.array([who for _, who, _ in images]),
        width=np.array([100] * len(images)),
        height=np.array([100] * len(images)),
        face_img=np.array([r[0] for r in rows], dtype=np.int64),
        box=np.array([r[1] for r in rows], dtype=np.float32),
        score=np.array([0.95] * len(rows), dtype=np.float32),
        emb=np.array([r[2] for r in rows], dtype=np.float32),
    )
    return npz


def lula_for_prabowo(tmp_path: Path) -> Path:
    """Identity 'Prabowo Subianto': five Commons photos, four of them titled and faced Lula."""
    images = [
        (f'Prabowo/Lula da Silva {i}.jpg', 'Prabowo Subianto', [(OTHER_BOX, OTHER)])
        for i in range(4)
    ]
    images.append(('Prabowo/Prabowo Subianto 2019.jpg', 'Prabowo Subianto', [(OWN_BOX, OWN)]))
    return extraction(tmp_path, images)


def anna_and_prabowo(tmp_path: Path) -> Path:
    """Anna Berg, titled right in four photos; Prabowo Subianto, whose majority face is Lula's."""
    images = [
        (f'Anna Berg/Anna Berg {i}.jpg', 'Anna Berg', [(OWN_BOX, OWN), (OTHER_BOX, OTHER)])
        for i in range(4)
    ]
    images += [
        (f'Prabowo/Lula da Silva {i}.jpg', 'Prabowo Subianto', [(OTHER_BOX, OTHER)])
        for i in range(4)
    ]
    images.append(('Prabowo/Prabowo Subianto 2019.jpg', 'Prabowo Subianto', [(OWN_BOX, OWN)]))
    return extraction(tmp_path, images)


def stem_titles(faces: Path) -> dict[str, str]:
    """The Commons titles of a fake extraction: the file name without its extension."""
    return {str(f): PurePosixPath(str(f)).stem for f in np.load(faces)['files']}


def reference_file(tmp_path: Path, *entries: dict[str, Any]) -> Path:
    path = tmp_path / 'refs.json'
    path.write_text(json.dumps({'references': list(entries)}))
    return path


def entry(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'identity': 'Prabowo Subianto',
        'path': 'Prabowo/Prabowo Subianto 2019.jpg',
        'box': OWN_BOX,
        'verified_by': 'haiku judge wf_x and the coordinator',
        'verified_on': '2026-12-02',
    }
    return base | over


def stamped(photos: list[dict[str, Any]], refused: dict[str, str] | None = None) -> dict[str, Any]:
    """A manifest whose boxes were set from the curated references (``identity_references.stamp``)."""
    return {
        'photos': photos,
        'references': {
            'file': 'identity_references.json',
            'sha256': '0' * 64,
            'refused': refused or {},
        },
    }
