#!/usr/bin/env python3
"""Write `tiny_pe_rect/model.json`: the manifest of the tiny PE model with rectangular shape buckets, as the
converter (`export/weights/pe.py`, `bucket_forms`) writes them. It is `tiny_pe/model.json` with the buckets
replaced, so the file only needs the committed fixture, not `perception_models`:

    .venv/bin/python -I engine/crates/vit_rs/tests/fixtures/make_rect_manifest.py

`tests/rect_buckets.rs` reads the folder with `vit_rs`'s own spec reader. The file is regenerated, not edited.
"""

from __future__ import annotations

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (ROOT / 'export', ROOT):
    sys.path.insert(0, str(_dir))

from weights import common, pe


BUCKETS = ((32, 32), (24, 32), (32, 24), (192, 256))


def main() -> int:
    manifest = common.load_manifest(HERE / 'tiny_pe')
    manifest.spec['buckets'] = pe.bucket_forms(BUCKETS)
    out = HERE / 'tiny_pe_rect'
    out.mkdir(exist_ok=True)
    common.store_manifest(out, manifest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
