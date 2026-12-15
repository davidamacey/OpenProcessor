"""The zips row looks into the entries: a planted photo under a neutral name is a leak (lane c15-kit3)."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from PIL import Image

from scripts.bench import _share_planted as planted, _share_rows_privacy as privacy
from tests.scripts.test_share_eval import make_run


if TYPE_CHECKING:
    from pathlib import Path


def picture(colour: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', (24, 24), colour).save(out, 'JPEG', quality=95)
    return out.getvalue()


def stage_planted(run_work: Path, manifest: planted.Manifest) -> dict[str, bytes]:
    """Write every never-shared planted file (a picture each, never the same twice) as the kit stages them."""
    staged = {}
    for n, item in enumerate(i for i in manifest.items if not i.shared):
        blob = picture((n % 256, (n * 7) % 256, (n * 13) % 256)) + n.to_bytes(2, 'big')
        (run_work / 'main').mkdir(parents=True, exist_ok=True)
        (run_work / 'main' / item.file).write_bytes(blob)
        staged[item.file] = blob
    return staged


def test_a_zip_that_holds_nothing_planted_passes(tmp_path: Path) -> None:
    run, fake = make_run(tmp_path)
    stage_planted(run.work, run.manifest)
    fake.zip_entries = {'photo-1.jpg': picture((1, 2, 3))}
    assert [c.name for c in privacy.zip_privacy(run) if not c.ok] == []


def test_a_planted_photo_under_a_neutral_name_fails_every_choice(tmp_path: Path) -> None:
    run, fake = make_run(tmp_path)
    staged = stage_planted(run.work, run.manifest)
    leaked = next(iter(staged.values()))
    fake.zip_entries = {'photo-1.jpg': picture((1, 2, 3)), 'photo-2.jpg': leaked}
    failed = [c.name for c in privacy.zip_privacy(run) if not c.ok]
    assert failed == ['zip_keep', 'zip_coarse', 'zip_drop', 'zip_strip']


def test_a_planted_photo_whose_tags_were_rewritten_is_found_by_its_pixels(tmp_path: Path) -> None:
    run, fake = make_run(tmp_path)
    stage_planted(run.work, run.manifest)
    item = next(i for i in run.manifest.items if not i.shared)
    pixels = picture((90, 90, 90))
    (run.work / 'main' / item.file).write_bytes(
        pixels + b'\x00tagged'
    )  # trailing bytes: the stored copy differs
    fake.zip_entries = {'photo-5.jpg': pixels}
    failed = [c.name for c in privacy.zip_privacy(run) if not c.ok]
    assert failed == ['zip_keep', 'zip_coarse', 'zip_drop', 'zip_strip']
