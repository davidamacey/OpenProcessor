"""Chapter 9 evaluation kit (lane EK9): the set makers, the registered bars and the row scoring.

Every expected value below is counted by hand in the test, never taken from the code under test.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _eval_sets_edited as edited_sets,
    library_eval_completeness as kit,
)
from src.services.curation.bulk_ingest.folder_scan import SETTLE_S


if TYPE_CHECKING:
    from pathlib import Path

SRC = sets.Source('pool', 'https://example.org/pool', 'CC0')


def jpegs(folder: Path, n: int, prefix: str = 'p', size: int = 24) -> list[Path]:
    """``n`` distinct tiny JPEGs (distinct bytes)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        path = folder / f'{prefix}{i:04d}.jpg'
        image = Image.new('RGB', (size, size), (i % 256, (i * 7) % 256, (i * 13) % 256))
        image.putpixel((0, 0), (i // 256, 255, 0))  # past 256 photos the colours repeat
        image.save(path)
        out.append(path)
    return out


def tree_files(root: Path) -> dict[str, str]:
    """Every file under ``root`` with its SHA-256."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*'))
        if p.is_file()
    }


# ------------------------------------------------------------------ plumbing


def test_a_path_outside_the_work_folder_is_refused(tmp_path: Path) -> None:
    tree = sets.WorkTree(tmp_path / 'work')
    for parts in (('..', 'x'), ('a', '..', '..', 'x'), ('/etc/x',)):
        with pytest.raises(sets.PathEscapeError):
            tree.under(*parts)
    assert tree.under('a', 'b') == (tmp_path / 'work' / 'a' / 'b').resolve()


def test_a_symlink_that_leaves_the_work_folder_is_refused(tmp_path: Path) -> None:
    (tmp_path / 'work').mkdir()
    (tmp_path / 'outside').mkdir()
    (tmp_path / 'work' / 'link').symlink_to(tmp_path / 'outside')
    with pytest.raises(sets.PathEscapeError):
        sets.WorkTree(tmp_path / 'work').write(b'x', 'link', 'f')
    assert not (tmp_path / 'outside' / 'f').exists()


def test_slices_of_one_pool_are_disjoint_and_stable(tmp_path: Path) -> None:
    pool = jpegs(tmp_path / 'pool', 30)
    a = sets.slice_pool(pool, {'x': 10, 'y': 12}, seed=3)
    b = sets.slice_pool(list(reversed(pool)), {'x': 10, 'y': 12}, seed=3)
    assert a == b
    assert not set(a['x']) & set(a['y'])
    assert len(a['x']) == 10
    assert a != sets.slice_pool(pool, {'x': 10, 'y': 12}, seed=4)
    with pytest.raises(SystemExit, match='sets need 50'):
        sets.slice_pool(pool, {'x': 50}, seed=3)


def test_a_file_without_a_source_has_no_manifest(tmp_path: Path) -> None:
    tree = sets.WorkTree(tmp_path / 'work')
    tree.write(b'a', 's', 'one.bin')
    tree.write(b'b', 's', 'two', 'x.bin')
    with pytest.raises(ValueError, match=re.escape('two/x.bin has no source')):
        sets.finish(tree, 's', seed=0, sources=[SRC], origin={'one': 'pool'}, truth={})
    with pytest.raises(ValueError, match='does not list'):
        sets.finish(tree, 's', seed=0, sources=[SRC], origin={'': 'nope'}, truth={})
    m = sets.finish(
        tree, 's', seed=0, sources=[SRC], origin={'one': 'pool', 'two/': 'pool'}, truth={}
    )
    assert [f['path'] for f in m['files']] == ['one.bin', 'two/x.bin']
    assert m['files'][0]['sha256'] == hashlib.sha256(b'a').hexdigest()


# ------------------------------------------------------------------ folders


def test_folder_counts_are_the_photos_in_a_folder_and_below() -> None:
    files = {
        'a/1.jpg': 'a',
        'a/2.jpg': 'a',
        'a/b/3.jpg': 'a/b',
        'a-b/4.jpg': 'a-b',
        'a/b/c/5.jpg': 'a/b/c',
        'top.jpg': '',
    }
    # a: its 2 files + 1 in a/b + 1 in a/b/c = 4; a/b: 2; a/b/c: 1; a-b is a sibling of a and not below it
    assert sets.folder_counts(files, ['a', 'a/b', 'a/b/c', 'a-b', 'a/empty']) == {
        'a': 4,
        'a/b': 2,
        'a/b/c': 1,
        'a-b': 1,
        'a/empty': 0,
    }


def test_the_folder_tree_is_six_deep_uneven_has_one_empty_folder_and_the_siblings(
    tmp_path: Path,
) -> None:
    pool = jpegs(tmp_path / 'pool', sets.FOLDER_PHOTOS, size=8)
    tree = sets.WorkTree(tmp_path / 'work')
    m = sets.make_folders(tree, pool, SRC, seed=5)
    truth = m['truth']
    folders = truth['folders']
    assert max(f.count('/') + 1 for f in folders) == sets.FOLDER_DEPTH
    for name in sets.SIBLING_NAMES:
        assert name in folders
    assert len(truth['file_folders']) == sets.FOLDER_PHOTOS == len(m['files'])
    on_disk = {
        p.relative_to(tmp_path / 'work' / 'folders' / 'tree').as_posix()
        for p in (tmp_path / 'work' / 'folders' / 'tree').rglob('*.jpg')
    }
    assert on_disk == set(truth['file_folders'])
    assert truth['counts'][truth['empty_folder']] == 0
    assert 'tree/' + truth['empty_folder'] in m['empty_dirs']
    per_folder = [sum(1 for f in truth['file_folders'].values() if f == d) for d in folders]
    assert len(set(per_folder)) > 5  # uneven: many different counts
    assert max(per_folder) > 2 * (sets.FOLDER_PHOTOS // len(folders))
    assert truth['counts'] == sets.folder_counts(truth['file_folders'], folders)


def test_the_folder_set_is_the_same_for_the_same_seed(tmp_path: Path) -> None:
    pool = jpegs(tmp_path / 'pool', sets.FOLDER_PHOTOS, size=8)
    one = sets.make_folders(sets.WorkTree(tmp_path / 'one'), pool, SRC, seed=2)
    two = sets.make_folders(sets.WorkTree(tmp_path / 'two'), pool, SRC, seed=2)
    other = sets.make_folders(sets.WorkTree(tmp_path / 'three'), pool, SRC, seed=3)
    assert tree_files(tmp_path / 'one') == tree_files(tmp_path / 'two')
    assert one == two
    assert other['truth']['file_folders'] != one['truth']['file_folders']


def test_the_folder_set_needs_its_2000_photos(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match='needs 2000'):
        sets.make_folders(sets.WorkTree(tmp_path / 'w'), jpegs(tmp_path / 'p', 10), SRC)


# ------------------------------------------------------------------ health


def health_set(tmp_path: Path, seed: int = 0, name: str = 'work') -> tuple[Path, dict[str, Any]]:
    pool = jpegs(tmp_path / 'pool', sets.HEALTH_PHOTOS + 1, size=32)
    tree = sets.WorkTree(tmp_path / name)
    m = sets.make_health(tree, pool[:-1], pool[-1], SRC, seed=seed)
    return tmp_path / name / 'health', m


def test_the_health_plan_names_three_different_photos_and_the_damage(tmp_path: Path) -> None:
    set_dir, m = health_set(tmp_path)
    plan = m['truth']['plan']
    flipped = plan['flipped']
    original = (set_dir / 'photos' / flipped['file']).read_bytes()
    assert 0 < flipped['offset'] < len(original)
    damaged = sets.flip_byte(original, flipped['offset'])
    assert [i for i in range(len(original)) if damaged[i] != original[i]] == [flipped['offset']]
    assert hashlib.sha256(damaged).hexdigest() == flipped['sha256_after']
    assert len({plan['removed']['file'], flipped['file'], plan['decoy']['of']}) == 3
    assert (set_dir / 'faults' / sets.DECOY_FILE).read_bytes() == (
        set_dir / 'photos' / plan['decoy']['of']
    ).read_bytes()
    assert (set_dir / 'faults' / sets.UNKNOWN_FAULT).is_file()
    assert not (set_dir / 'photos' / sets.UNKNOWN_FAULT).exists()


def test_the_health_plan_depends_only_on_the_seed(tmp_path: Path) -> None:
    _, one = health_set(tmp_path / 'a', seed=1)
    _, same = health_set(tmp_path / 'b', seed=1)
    _, other = health_set(tmp_path / 'c', seed=2)
    assert one['truth'] == same['truth']
    assert other['truth']['plan']['removed'] != one['truth']['plan']['removed'] or (
        other['truth']['plan']['flipped'] != one['truth']['plan']['flipped']
    )


def test_a_seeded_shuffle_is_not_the_global_random(tmp_path: Path) -> None:
    random.seed(1)
    _, one = health_set(tmp_path / 'a', seed=7)
    random.seed(99)
    _, two = health_set(tmp_path / 'b', seed=7)
    assert json.dumps(one['truth'], sort_keys=True) == json.dumps(two['truth'], sort_keys=True)


# ------------------------------------------------------------------ edited copies and bursts


class Recorder:
    """The ``Exif`` calls of a maker, recorded instead of written (the real ExifTool is tested apart)."""

    def __init__(self) -> None:
        self.tags: dict[Path, dict[str, Any]] = {}
        self.xmp: dict[Path, bytes] = {}
        self.structs: dict[Path, dict[str, str]] = {}

    def get_tag(self, path: Path, tag: str) -> str | None:
        return None

    def set_tags(self, path: Path, tags: Any) -> None:
        self.tags.setdefault(path, {}).update(tags)

    def write_xmp(self, path: Path, packet: bytes) -> None:
        self.xmp[path] = packet

    def set_struct(self, path: Path, tag: str, value: str) -> None:
        self.structs.setdefault(path, {})[tag] = value


FPS = 10
LEVEL_PER_FRAME = (
    3  # a frame's grey level is 3 x its index: the test reads the index back from the pixels
)


def write_video(path: Path, frames: int = 80) -> Path:
    """A tiny clip whose frame ``i`` is a flat ``3 * i`` grey with a moving bar (so frames differ)."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*'mp4v'), FPS, (64, 48))
    for i in range(frames):
        frame = np.full((48, 64, 3), LEVEL_PER_FRAME * i, dtype=np.uint8)
        frame[:, (i * 3) % 60 : (i * 3) % 60 + 4] = 255 - LEVEL_PER_FRAME * i
        writer.write(frame)
    writer.release()
    return path


def level_of(path: Path) -> float:
    """The median of the left 16 columns of a frame (the flat part; the moving bar is a quarter of them at most)."""
    import numpy as np

    return float(np.median(np.asarray(Image.open(path).convert('L'))[:, :16]))


def test_burst_starts_leave_three_seconds_between_bursts() -> None:
    # 30 s at 30 fps = 900 frames; a burst spans (6 - 1) x 2 = 10 frames; first start 2 s = frame 60, then every
    # 90 frames while start + 10 <= 899: 60, 150, ..., 870 (870 + 10 = 880) and 960 is past the end -> 10 bursts
    assert edited_sets.burst_starts(900, 30.0) == [60, 150, 240, 330, 420, 510, 600, 690, 780, 870]
    assert (
        edited_sets.burst_starts(50, 30.0) == []
    )  # a clip shorter than the first start gives none


def test_an_edit_is_cropped_changed_and_the_same_for_the_same_seed(tmp_path: Path) -> None:
    src = jpegs(tmp_path / 'src', 1, size=64)[0]
    edited_sets.edit_image(src, tmp_path / 'a.jpg', seed=1)
    edited_sets.edit_image(src, tmp_path / 'b.jpg', seed=1)
    edited_sets.edit_image(src, tmp_path / 'c.jpg', seed=2)
    assert (tmp_path / 'a.jpg').read_bytes() == (tmp_path / 'b.jpg').read_bytes()
    assert (tmp_path / 'a.jpg').read_bytes() != (tmp_path / 'c.jpg').read_bytes()
    with Image.open(tmp_path / 'a.jpg') as edit:
        assert edit.size[0] < 64 or edit.size[1] < 64  # cropped


def edited_set(
    tmp_path: Path, seed: int = 0, name: str = 'work'
) -> tuple[Path, dict[str, Any], Recorder]:
    pool = jpegs(tmp_path / 'pool', 40, size=32)
    video = write_video(tmp_path / 'v.mp4')
    rec = Recorder()
    tree = sets.WorkTree(tmp_path / name)
    m = edited_sets.make_edited(
        tree,
        pool,
        [edited_sets.VideoSource(video, 'video')],
        [SRC, sets.Source('video', 'https://example.org/v', 'CC BY-SA 4.0')],
        rec,
        seed=seed,
        base_photos=30,
        pairs=6,
        burst_edits=3,
    )
    return tmp_path / name / 'edited', m, rec


def test_the_edited_set_has_the_counts_the_card_asks_for(tmp_path: Path) -> None:
    root, m, _ = edited_set(tmp_path)
    t = m['truth']
    frames = [f for b in t['bursts'] for f in b['frames']]
    assert len(t['bursts']) == 2  # 8 s at 10 fps: starts at 20 and 50
    assert len(frames) == 2 * edited_sets.BURST_LEN
    assert len(t['pairs']) == 6
    assert len(t['burst_edits']) == 3
    assert len(t['singles']) == 30 - 6 - len(frames)
    base = {p['original'] for p in t['pairs']} | {f['file'] for f in frames} | set(t['singles'])
    assert len(base) == 30  # the 1,000 of the card, here 30
    edits = {p['edit'] for p in t['pairs']} | {e['edit'] for e in t['burst_edits']}
    assert not base & edits
    on_disk = {p.name for p in (root / 'photos').iterdir()}
    assert on_disk == base | edits


def test_burst_frames_come_from_one_video_in_order(tmp_path: Path) -> None:
    root, m, _ = edited_set(tmp_path)
    for burst in m['truth']['bursts']:
        idx = [f['frame_index'] for f in burst['frames']]
        assert idx == [
            burst['start_frame'] + i * edited_sets.BURST_STRIDE
            for i in range(edited_sets.BURST_LEN)
        ]
        levels = [level_of(root / 'photos' / f['file']) for f in burst['frames']]
        for lv, i in zip(levels, idx, strict=True):
            assert (
                abs(lv - LEVEL_PER_FRAME * i) < 9
            )  # the pixels are that frame of the clip (lossy codec)
        assert levels == sorted(levels)
        assert {f['video'] for f in burst['frames']} == {'video'}


def test_an_edit_carries_the_time_and_camera_of_its_original_and_another_software(
    tmp_path: Path,
) -> None:
    root, m, rec = edited_set(tmp_path)
    t = m['truth']

    def tags(name: str) -> dict[str, Any]:
        return rec.tags[(root / 'photos' / name).resolve()]

    same = ('EXIF:DateTimeOriginal', 'EXIF:SubSecTimeOriginal', 'EXIF:Make', 'EXIF:Model')
    for pair in t['pairs']:
        a, b = tags(pair['original']), tags(pair['edit'])
        assert [a[k] for k in same] == [b[k] for k in same]
        assert a['EXIF:Software'] != b['EXIF:Software']
        assert b['EXIF:Software'] in edited_sets.EDITORS
    for edit in t['burst_edits']:
        a, b = tags(edit['frame']), tags(edit['edit'])
        assert [a[k] for k in same] == [b[k] for k in same]
        assert a['EXIF:Software'] != b['EXIF:Software']


def test_burst_frames_share_camera_and_software_and_fall_within_two_seconds(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime

    root, m, rec = edited_set(tmp_path)
    for burst in m['truth']['bursts']:
        rows = [rec.tags[(root / 'photos' / f['file']).resolve()] for f in burst['frames']]
        assert len({(r['EXIF:Make'], r['EXIF:Model'], r['EXIF:Software']) for r in rows}) == 1
        times = [
            datetime.strptime(r['EXIF:DateTimeOriginal'], '%Y:%m:%d %H:%M:%S')
            .replace(tzinfo=UTC)
            .timestamp()
            + int(r['EXIF:SubSecTimeOriginal']) / 1000
            for r in rows
        ]
        assert times == sorted(times)
        assert len(set(times)) == len(times)
        assert times[-1] - times[0] <= 2.0
    # outside the 12 burst frames: 18 base photos + 6 pair edits + 3 burst edits = 27 times; each pair edit repeats
    # its original's time (6 repeats), a burst edit carries its frame's time, which is not counted here
    in_burst = {f['file'] for b in m['truth']['bursts'] for f in b['frames']}
    seconds = [r['EXIF:DateTimeOriginal'] for p, r in rec.tags.items() if p.name not in in_burst]
    assert len(seconds) == 30 - len(in_burst) + 6 + 3
    assert len(set(seconds)) == 27 - 6


def test_a_burst_edit_belongs_to_an_inside_frame_and_names_its_neighbour(tmp_path: Path) -> None:
    _, m, _ = edited_set(tmp_path)
    frames = {b['burst']: b['frames'] for b in m['truth']['bursts']}
    keys = set()
    for e in m['truth']['burst_edits']:
        fs = frames[e['burst']]
        assert 1 <= e['k'] <= edited_sets.BURST_LEN - 2
        assert e['frame'] == fs[e['k']]['file']
        assert e['neighbour'] == fs[e['k'] + 1]['file']
        keys.add((e['burst'], e['k']))
    assert len(keys) == len(m['truth']['burst_edits'])


def test_the_edited_set_is_the_same_for_the_same_seed(tmp_path: Path) -> None:
    _, one, _ = edited_set(tmp_path / 'a', seed=4)
    _, two, _ = edited_set(tmp_path / 'b', seed=4)
    _, other, _ = edited_set(tmp_path / 'c', seed=5)
    assert one['truth'] == two['truth']
    assert [f['sha256'] for f in one['files']] == [f['sha256'] for f in two['files']]
    assert other['truth'] != one['truth']


# ------------------------------------------------------------------ inputs and the work folder


def test_the_val_pool_leaves_out_the_photos_of_the_folders_set(tmp_path: Path) -> None:
    root = tmp_path / 'data'
    (root / 'op-bench-v1' / 'manifests').mkdir(parents=True)
    (root / 'op-bench-v1' / 'manifests' / 'coco2k.txt').write_text(
        'images/coco/train/images/b.jpg\nimages/coco/test/images/d.jpg\n'
    )
    jpegs(root / 'coco_val2017' / 'val2017', 5, prefix='x')
    for name in (
        'b',
        'd',
    ):  # the same file name as a folders-set photo: the library must not meet it twice
        (root / 'coco_val2017' / 'val2017' / f'{name}.jpg').write_bytes(b'x')
    pool = kit.Inputs(root).val_pool()
    assert [p.name for p in pool] == [f'x{i:04d}.jpg' for i in range(5)]


def test_the_makers_write_only_inside_the_work_folder(tmp_path: Path) -> None:
    (tmp_path / 'sandbox').mkdir()
    before = tree_files(tmp_path)
    _, _ = health_set(tmp_path / 'sandbox')
    after = tree_files(tmp_path)
    assert {k for k in after if k not in before and not k.startswith('sandbox/')} == set()
    assert {k for k in before if k.startswith('sandbox/pool')} == set()
    assert all(k.startswith('sandbox/') for k in after if k not in before)


def test_the_planted_faults_are_what_the_manifest_says(tmp_path: Path) -> None:
    set_dir, m = health_set(tmp_path)
    plan = m['truth']['plan']
    before = tree_files(set_dir / 'photos')
    assert len(before) == sets.HEALTH_PHOTOS
    stamp = (set_dir / 'photos' / plan['flipped']['file']).stat().st_mtime_ns
    sets.plant_decoy(set_dir, plan)
    sets.apply_faults(set_dir, plan)
    assert (set_dir / 'photos' / plan['flipped']['file']).stat().st_mtime_ns == stamp
    after = tree_files(set_dir / 'photos')
    removed, flipped = plan['removed']['file'], plan['flipped']['file']
    assert set(before) - set(after) == {removed}
    assert set(after) - set(before) == {sets.UNKNOWN_FAULT, sets.DECOY_FILE}
    assert {k for k in after if k in before and after[k] != before[k]} == {flipped}
    assert after[flipped] == plan['flipped']['sha256_after']
    damaged = (set_dir / 'photos' / flipped).read_bytes()
    original = (tmp_path / 'pool' / flipped).read_bytes()
    assert [i for i in range(len(damaged)) if damaged[i] != original[i]] == [
        plan['flipped']['offset']
    ]
    assert after[sets.DECOY_FILE] == before[plan['decoy']['of']]
    assert after[sets.UNKNOWN_FAULT] not in set(before.values())
    assert len({removed, flipped, plan['decoy']['of'], plan['edited']['file']}) == 4


def test_the_edit_is_another_picture_of_the_same_photo_saved_over_its_file_with_a_new_time(
    tmp_path: Path,
) -> None:
    set_dir, m = health_set(tmp_path)
    plan = m['truth']['plan']
    name = plan['edited']['file']
    original = (set_dir / 'photos' / name).read_bytes()
    replacement = (set_dir / 'faults' / sets.EDITED_FILE).read_bytes()
    assert hashlib.sha256(replacement).hexdigest() == plan['edited']['sha256_after']
    assert replacement != original
    assert Image.open(set_dir / 'faults' / sets.EDITED_FILE).size[0] > 0, 'the edit is a picture'
    before = tree_files(set_dir / 'photos')
    stamp = (set_dir / 'photos' / name).stat().st_mtime_ns

    sets.plant_edit(set_dir, plan)
    sets.apply_faults(set_dir, plan)

    after = tree_files(set_dir / 'photos')
    assert after[name] == plan['edited']['sha256_after']
    assert (set_dir / 'photos' / name).stat().st_mtime_ns > stamp, (
        'an edit has a new time; bit rot has not'
    )
    changed = {k for k in after if k in before and after[k] != before[k]}
    assert changed == {name, plan['flipped']['file']}
    older = {plan['removed']['file'], plan['flipped']['file'], plan['decoy']['of']}
    assert len(older | {name}) == 4, 'the edit is a fourth, different photo'


def test_the_older_picks_of_a_seed_do_not_move_when_the_edit_was_added() -> None:
    names = [f'p{i:04d}.jpg' for i in range(300)]
    plan = sets.plan_health(random.Random(0), names, dict.fromkeys(names, 1000))
    old = random.Random(0).sample(sorted(names), 3)
    assert [plan['removed']['file'], plan['flipped']['file'], plan['decoy']['of']] == old


def test_the_planted_repeat_is_old_enough_for_the_folder_scan_to_queue(tmp_path: Path) -> None:
    # the folder scan leaves a file written in the last SETTLE_S seconds for the next pass; the row scans
    # right after planting, so a fresh decoy would get no ingest row and the health run would call it unknown
    set_dir, m = health_set(tmp_path)
    sets.plant_decoy(set_dir, m['truth']['plan'])
    age_s = time.time() - (set_dir / 'photos' / sets.DECOY_FILE).stat().st_mtime
    assert age_s > 10 * SETTLE_S


def test_repairing_the_faults_restores_the_original_bytes(tmp_path: Path) -> None:
    set_dir, m = health_set(tmp_path)
    plan = m['truth']['plan']
    before = tree_files(set_dir / 'photos')
    originals = {n: (set_dir / 'photos' / n).read_bytes() for n in before}
    stamp = (set_dir / 'photos' / plan['flipped']['file']).stat().st_mtime_ns
    sets.plant_decoy(set_dir, plan)
    sets.apply_faults(set_dir, plan)
    sets.repair_faults(set_dir, plan, originals)
    assert (set_dir / 'photos' / plan['flipped']['file']).stat().st_mtime_ns == stamp
    after = tree_files(set_dir / 'photos')
    assert {k: v for k, v in after.items() if k != sets.DECOY_FILE} == before


def test_the_cosines_mode_prints_the_cut(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    classes = {
        'edit_pair': [0.99, 0.98, 0.97, 0.96],
        'edit_vs_own_frame': [0.97, 0.96],
        'unrelated': [0.80, 0.85, 0.93],
    }
    path = tmp_path / 'cos.json'
    path.write_text(json.dumps(classes))
    assert kit.main(['--cosines', str(path)]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer['edited_copy_cut'] == 0.93
    assert answer['classes'] == {'edit_pair': 4, 'edit_vs_own_frame': 2, 'unrelated': 3}
