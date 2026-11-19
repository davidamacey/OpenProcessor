"""The live harness seeds image ids the derived routes accept (gate R6)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from scripts.curation.seed_live_harness import _write_images
from src.domain.derived_keys import check_image_id


def test_seeded_image_ids_are_valid_wire_ids_and_distinct() -> None:
    with tempfile.TemporaryDirectory() as root:
        docs = _write_images(Path(root), 12)
    ids = [check_image_id(d['image_id']) for d in docs]
    assert len(set(ids)) == len(ids)
