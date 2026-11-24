"""Per-project vectors and files the isolation environment is seeded with."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

import numpy as np
from integration.ingest_fakes import jpeg_bytes

from curation.cross_project_leak._constants import EMBED_DIM


if TYPE_CHECKING:
    from pathlib import Path


def _source_root() -> str:
    """The shared source-image root (``OP_SOURCE_ROOT``, set by the fixture)."""
    return os.environ.get('OP_SOURCE_ROOT', '/images')


def _vec(i: int) -> list[float]:
    """A distinct unit embedding per seeded item (the same across projects,
    so both passes see the same data shapes)."""
    v = np.random.default_rng(i).normal(size=EMBED_DIM)
    return (v / np.linalg.norm(v)).tolist()


def _job_dirs(slug: str, tmp_path: Path) -> list[Path]:
    """The per-project job dirs P1 routes through ``project_jobs_dir``."""
    roots = [
        tmp_path / 'jobs' / name for name in ('probe', 'select', 'scores', 'viz', 'region_drain')
    ]
    return [root / 'projects' / slug for root in roots]


def _seed_files(record: Any, tmp_path: Path) -> list[Path]:
    """Seed ``record``'s filesystem state; return the dirs that are its own
    (so a later pass can check they stay unchanged)."""
    from src.config.project_context import bind_project
    from src.services.detection.fp_store import FalsePositiveCentroidStore

    slug = record.slug
    res = record.resources
    state = {
        'job_id': f'{slug}-job-state',
        'status': 'completed',
        'result': {'crop_ids': [f'{slug}-item-0001']},
    }
    # Source images every project may ingest from (the shared source root).
    images = tmp_path / 'images' / slug
    images.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(('img-0001', 'new-0001', 'new-0002', 'lab-0001')):
        (images / f'{slug}-{name}.jpg').write_bytes(jpeg_bytes(i + len(slug)))
    (images / f'{slug}-lab-0001.txt').write_text('1 0.5 0.5 0.4 0.4\n', encoding='utf-8')
    own_dirs = list(_job_dirs(slug, tmp_path))
    for job_dir in own_dirs:
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / 'state.json').write_text(json.dumps(state), encoding='utf-8')
    with bind_project(record):
        # The same ``trained_at`` in every project: a cache keyed only by
        # it would serve one project's scored crops to another.
        FalsePositiveCentroidStore().save(
            np.eye(1, EMBED_DIM, dtype=np.float32),
            {'trained_at': '2026-01-01T00:00:00Z', 'subids': [f'{slug}-fp-0001']},
        )
    for sub in ('exports', 'uploads'):
        (res.export_root if sub == 'exports' else res.upload_root).mkdir(
            parents=True, exist_ok=True
        )
    return [
        *own_dirs,
        res.project_state_dir,
        res.export_root.parent,  # holds the false-positive centroids
        res.class_registry_path.parent,
    ]
