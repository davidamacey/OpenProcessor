"""The judged pool: every photo a vision judge has scored for a colour, with its verdict.

A judged folder gives, per colour, numbered tiles; its verdicts give the tiles judged ``no`` and ``unsure``
(the rest are yes, and unsure counts as yes, as the gate reads it). Tiles map to source files either
through the folder's own ``index.json`` (folders written by ``judge_folder.py``, keyed by the COCO stem) or
through a map made by ``match_judge.py`` (the kit's folders, keyed by library photo id).

The pool is tuning data: a rule tuned on it must be checked on photos no judge has seen (a fresh folder).
``head_precision`` reads a rule's first 50 against the pool: the yes share among the judged photos of that
head, and how many of the 50 were judged at all.

Usage (summary of the pool):
    .venv/bin/python scripts/research/colour_names/pool.py --repo REPO --scratch DIR_WITH_W10_MAP
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def tiles_of_folder(folder: Path) -> dict[str, dict[str, str]]:
    """``{colour: {tile: file}}`` of a folder written by ``judge_folder.py``."""
    index = json.loads((folder / 'index.json').read_text())
    return {
        colour: {name.split('_', 1)[0]: f'{stem}.jpg' for stem, name in by_stem.items()}
        for colour, by_stem in index.items()
    }


def verdicts_of(paths: list[Path], key: str | None) -> dict[str, dict[str, list[str]]]:
    """The verdicts of one folder, merged over files (``key``: the folder's entry when a file holds several)."""
    out: dict[str, dict[str, list[str]]] = {}
    for p in paths:
        d = json.loads(p.read_text())
        out.update(d[key] if key else d)
    return out


class Pool:
    """Per colour, ``{file: True (yes) | False (no)}``. A photo judged twice keeps its last verdict."""

    def __init__(self) -> None:
        self.by_colour: dict[str, dict[str, bool]] = {}

    def add(
        self, tiles: dict[str, dict[str, str]], verdicts: dict[str, dict[str, list[str]]]
    ) -> None:
        for colour, by_tile in tiles.items():
            if colour not in verdicts:
                continue
            no = set(verdicts[colour].get('no', []))
            mine = self.by_colour.setdefault(colour, {})
            for tile, file in by_tile.items():
                mine[file] = tile not in no

    def head_precision(self, colour: str, head: list[str]) -> tuple[float, int]:
        """``(yes share among judged, judged count)`` of the files ``head``."""
        judged = [self.by_colour.get(colour, {}).get(f) for f in head]
        known = [v for v in judged if v is not None]
        return (float(np.mean(known)) if known else float('nan'), len(known))


def standard(repo: Path, scratch: Path) -> Pool:
    """The pool of chapter 9's colour row so far: the kit's first pass and the first candidate's two folders."""
    judge = repo / 'artifacts_local' / 'reports' / 'gates' / 'combined' / 'judge'
    sheets = repo / '.claude' / 'tmp' / 'colour_sheets'
    pool = Pool()
    pool.add(
        json.loads((scratch / 'w10_map.json').read_text()),
        verdicts_of([sheets / 'verdicts_first.json'], None),
    )
    cand = [sheets / 'verdicts_cand_j1.json', sheets / 'verdicts_cand_j2.json']
    pool.add(
        tiles_of_folder(judge / 'ch9_colour_candidate_a_current_ranked'), verdicts_of(cand, 'Y')
    )
    pool.add(tiles_of_folder(judge / 'ch9_colour_candidate_e_lch2_ranked'), verdicts_of(cand, 'X'))
    return pool


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--scratch', type=Path, required=True, help='folder holding w10_map.json')
    args = ap.parse_args(argv)
    pool = standard(args.repo, args.scratch)
    for colour, files in pool.by_colour.items():
        print(f'{colour:7s} judged {len(files):3d}  yes {sum(files.values()):3d}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
