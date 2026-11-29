"""The test split of an export in numbers: counted from its files once, at export time.

Both exporters call :func:`eval_summary` after their labels are on disk and write the result into
``manifest.json`` as ``eval_summary``. A bucket holds only finished exports, so the bake-off listing
reads that block (:func:`parse_eval_summary`) and never opens a label file; a folder store counts the
same split from its files with :func:`tally_test_split`, the one counting function.

Class identity is the name: ``class_names`` lists the names by the export's dense id, and the
per-class counts are keyed by that id only inside one export.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.accepted_formats import photo_extensions


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

IMAGE_SUFFIXES = frozenset(photo_extensions())
EVAL_SUMMARY_KEY = 'eval_summary'


@dataclass(frozen=True)
class SplitTally:
    """Objects and images of one split, per dense class id."""

    objects: Counter[int]
    images_per_class: Counter[int]
    n_images: int
    n_background: int


@dataclass(frozen=True)
class EvalSummary:
    """What :func:`eval_summary` wrote, read back: the export's names, its id map and its test split."""

    class_names: dict[int, str]
    export_id_map: dict[int, int]
    tally: SplitTally


def label_files_of_test(export_dir: Path) -> list[Path]:
    """The label files of the test split of the export folder ``export_dir``, sorted."""
    return sorted((export_dir / 'labels' / 'test').rglob('*.txt'))


def tally_test_split(export_dir: Path) -> SplitTally:
    """Per-class objects and images, the image count and the background count of the test split of
    the export folder ``export_dir``, counted from its label files and image folder."""
    objects: Counter[int] = Counter()
    images_per_class: Counter[int] = Counter()
    positive_stems: set[str] = set()
    stems: set[str] = set()
    for f in label_files_of_test(export_dir):
        stems.add(f.stem)
        seen: set[int] = set()
        for line in f.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                cid = int(float(parts[0]))
            except ValueError:
                continue
            objects[cid] += 1
            seen.add(cid)
        if seen:
            positive_stems.add(f.stem)
        for cid in seen:
            images_per_class[cid] += 1
    # every image has a label file (a background image an empty one); an export written without
    # image copies leaves images/test empty, so the copied files only ever add to the label stems
    images_dir = export_dir / 'images' / 'test'
    image_stems = set(stems)
    if images_dir.is_dir():
        image_stems |= {p.stem for p in images_dir.rglob('*') if p.suffix.lower() in IMAGE_SUFFIXES}
    n_images = len(image_stems)
    return SplitTally(
        objects, images_per_class, n_images, n_images - len(image_stems & positive_stems)
    )


def eval_summary(
    export_dir: Path, names: Sequence[str], export_id_map: Mapping[int, int]
) -> dict[str, Any]:
    """The ``eval_summary`` block of the manifest of the finished export folder ``export_dir``.

    ``names`` are the class names by dense id; ``export_id_map`` maps a registry class id to its
    dense id.
    """
    tally = tally_test_split(export_dir)
    return {
        'class_names': list(names),
        'export_id_map': {str(k): v for k, v in export_id_map.items()},
        'test': {
            'images': tally.n_images,
            'objects': sum(tally.objects.values()),
            'background_images': tally.n_background,
            'classes': [
                {
                    'export_id': cid,
                    'objects': tally.objects[cid],
                    'images': tally.images_per_class[cid],
                }
                for cid in sorted(tally.objects)
                if tally.objects[cid] > 0
            ],
        },
    }


def parse_eval_summary(manifest: Mapping[str, Any]) -> EvalSummary | None:
    """The ``eval_summary`` of ``manifest``; ``None`` when it has none or it is malformed."""
    raw: Any = manifest.get(EVAL_SUMMARY_KEY)
    try:
        test = raw['test']
        classes = test['classes']
        return EvalSummary(
            class_names=dict(enumerate(str(n) for n in raw['class_names'])),
            export_id_map={int(k): int(v) for k, v in raw['export_id_map'].items()},
            tally=SplitTally(
                objects=Counter({int(c['export_id']): int(c['objects']) for c in classes}),
                images_per_class=Counter({int(c['export_id']): int(c['images']) for c in classes}),
                n_images=int(test['images']),
                n_background=int(test['background_images']),
            ),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
