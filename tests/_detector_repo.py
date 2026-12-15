"""A model repository folder holding detectors, as the engine's repository holds them: a served manifest and a
``labels.txt`` per model. The code under test reads them like the real ones."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


def write_detector(
    root: Path,
    name: str,
    labels: tuple[str, ...] = ('car',),
    *,
    task: str = 'detect',
    size: int = 640,
) -> None:
    folder = root / name
    (folder / '1').mkdir(parents=True)
    manifest = {
        'task': task,
        'input_shape': [3, size, size],
        'spec': {'postprocess': {'kind': 'topk', 'max_det': 300}},
    }
    (folder / '1' / 'model.json').write_text(json.dumps(manifest), encoding='utf-8')
    (folder / 'labels.txt').write_text('\n'.join(labels) + '\n', encoding='utf-8')
