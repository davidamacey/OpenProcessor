#!/usr/bin/env python3
"""Chapter 9 evaluation of the library's completeness features on public data (lane EK9).

    # once: the public sets, each deterministic from --seed, each with <work>/<set>/manifest.json (sources,
    # licences, SHA-256 of every file) and the truth the rows score against
    python -I scripts/bench/library_eval_completeness.py --prepare --work <dir> \
        --data-root <folder holding the public sets> [--set folders|edited|health|all] [--seed 0]

The sets read only public data on disk; every write is inside ``--work`` (``_eval_sets_ch9.WorkTree``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import _eval_sets_ch9 as sets


if TYPE_CHECKING:
    from collections.abc import Sequence

COCO_2K_LIST = Path('op-bench-v1/manifests/coco2k.txt')
COCO_2K_ROOT = Path('op-bench-v1')
VAL_PHOTOS = Path('coco_val2017/val2017')
VIDEO_CLIPS = Path('video_testset_public')
BURST_CLIPS = (
    'jellyfin_1080p_avc_3M.mp4',
    'derived_hevc_hev1_1080p.mp4',
    'jellyfin_4k_hevc10_40M.mp4',
)
COCO_SOURCE = sets.Source(
    'coco',
    'https://cocodataset.org/#download',
    'images: Flickr terms of use, per-image Creative Commons licences; annotations CC BY 4.0',
    'COCO 2017 photos from the public download, unchanged',
)
VIDEO_SOURCE = sets.Source(
    'jellyfin-test-videos',
    'https://repo.jellyfin.org/test-videos/',
    'CC BY-SA 4.0 (as recorded in the video_testset manifest)',
    'public test clips; frames cut with OpenCV',
)
# Photos of the val2017 pool each set takes (disjoint: a library holding two sets must not see equal bytes twice).
POOL_SLICES = {'edited': sets.EDITED_BASE_PHOTOS, 'health': sets.HEALTH_PHOTOS + 1}
PREPARED = ('folders', 'edited', 'health')


@dataclass(frozen=True)
class Inputs:
    """The public files on disk the sets are made from."""

    data_root: Path

    def coco_2k(self) -> list[Path]:
        lines = (self.data_root / COCO_2K_LIST).read_text().split()
        return sorted(self.data_root / COCO_2K_ROOT / line for line in lines)

    def val_pool(self) -> list[Path]:
        """The val2017 photos that are not among the 2,000 of the folders set (by file name)."""
        taken = {p.name for p in self.coco_2k()}
        return sorted(p for p in (self.data_root / VAL_PHOTOS).glob('*.jpg') if p.name not in taken)

    def bursts(self) -> list[sets.VideoSource]:
        return [
            sets.VideoSource(self.data_root / VIDEO_CLIPS / n, VIDEO_SOURCE.name)
            for n in BURST_CLIPS
        ]


def prepare(
    tree: sets.WorkTree, inputs: Inputs, wanted: Sequence[str], seed: int
) -> dict[str, Any]:
    """Make the named sets; the answer is each set's file count and source names."""
    slices = sets.slice_pool(inputs.val_pool(), POOL_SLICES, seed)
    done: dict[str, Any] = {}
    with sets.ExifToolSession() as exif:
        for name in wanted:
            if name == 'folders':
                manifest = sets.make_folders(tree, inputs.coco_2k(), COCO_SOURCE, seed)
            elif name == 'edited':
                manifest = sets.make_edited(
                    tree,
                    slices['edited'],
                    inputs.bursts(),
                    [COCO_SOURCE, VIDEO_SOURCE],
                    exif,
                    seed=seed,
                )
            else:
                *photos, unknown = slices['health']
                manifest = sets.make_health(tree, photos, unknown, COCO_SOURCE, seed)
            done[name] = {
                'files': len(manifest['files']),
                'sources': [s['name'] for s in manifest['sources']],
            }
    return done


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--prepare', action='store_true', help='make the public test sets in --work'
    )
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--set', action='append', choices=[*PREPARED, 'all'], default=None)
    parser.add_argument(
        '--data-root', type=Path, required=True, help='the folder that holds the public sets'
    )
    parser.add_argument('--seed', type=int, default=sets.DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    chosen = args.set or ['all']
    wanted = list(PREPARED) if 'all' in chosen else list(chosen)
    print(
        json.dumps(
            prepare(sets.WorkTree(args.work), Inputs(args.data_root), wanted, args.seed), indent=1
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
