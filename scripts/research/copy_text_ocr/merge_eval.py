"""R3: the line merge (arm E) over every saved raw run; CPU only.

For each ``results/raw/<arm>/<set>.jsonl`` (or ``.jsonl.gz``) and each k, writes ``results/<arm>+E<k>_<set>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate import evaluate, load_truth, read_rows


KS = (0.5, 1.0, 1.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--only', nargs='*', default=None, help='arms to merge (default: all raw runs)')
    args = ap.parse_args()
    raw_root = args.results / 'raw'
    for arm_dir in sorted(raw_root.iterdir()):
        arm = arm_dir.name
        if args.only and arm not in args.only:
            continue
        for raw in sorted(arm_dir.glob('*.jsonl*')):
            name = raw.name.split('.')[0]
            truth = load_truth(args.sets / name)
            rows = read_rows(raw)
            meta_path = args.results / f'{arm}_{name}.json'
            meta = json.loads(meta_path.read_text()).get('arm', {}) if meta_path.exists() else {}
            for k in KS:
                out = evaluate(rows, truth, merge_k=k)
                out['arm'] = {**meta, 'merge_k': k}
                (args.results / f'{arm}+E{k}_{name}.json').write_text(json.dumps(out))
                t = out['totals']
                print(
                    f'{arm}+E{k} {name}: lines {t["lines_share"]:.3f} words {t["words_share"]:.3f} '
                    f'over-merge {t["over_merge_rate"]:.3f} served/photo {t["served_per_photo"]:.1f}'
                )


if __name__ == '__main__':
    main()
