"""The frame engine's sizes per installer profile.

The engine runs on the engine card in every profile, and every photo of an ingest goes through it.
A profile whose card has room gives it its working sizes (the region every model input is a slice
of, the CuPy pool cap, the frame budget); one without room runs it at the smallest sizes it starts
with, one decode lane and one worker.
``setup-openprocessor.sh`` mirrors the values (``_frame_engine_sizes_for_profile``) and
``openprocessor gpu plan`` sizes the engine from them (``scripts/lib/cli_gpu.sh``).

The smallest sizes are derived, not guessed: ``_need_bytes`` below is the engine's own frame-budget
rule (``engine/crates/frame_engine/src/photo/budget.rs`` ``need_bytes``, held to the engine's goldens), and
the sizes must hold the largest photo the engine decodes at all (its default
``OP_FRAME_ENGINE_MAX_MEGAPIXELS``) with every branch, plus the colour tables the engine's defaults
allow. A photo below that size a profile could not hold would fail on the install that is meant to
take it (gate op-c4: a 50 MP photo on a 282 MiB pool); one above it is refused ``huge``.

The minimal profile's models take its whole 8 GB budget, so the engine (a core service) runs
about 2 GB over it at the smallest sizes; docs-site/docs/deployment/gpu-sizing.mdx states that allowance.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from src.domain.derived_keys import RENDITIONS


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts' / 'codegen'))
import frame_engine_lane_budget as lane_budget


ROOT = Path(__file__).resolve().parent.parent
#: The engine's setting ranges, recorded from its settings reader (engine/crates/frame_engine/tests/golden/).
SETTING_RANGES = {
    r['field']: r
    for r in json.loads(
        (ROOT / 'engine/crates/frame_engine/tests/golden/settings_cases.json').read_text()
    )['ranges']
}
PROFILES = ROOT / 'config_templates' / 'profiles'
NAMES = ('micro', 'minimal', 'small', 'standard', 'library', 'full')
#: The profiles whose card floor and model memory the installer already knows (``_engine_need_gb``,
#: ``_profile_min_free_mib``). ``micro`` is the tiny footprint's profile: its floor is the footprint
#: table's ``MIN_FREE_VRAM_MIB`` (lane 8 reads it into the installer) and its engines' peak on a card
#: held to 3.2 GiB free is measured in the wave (deployment_profiles_plan sections 6.3 and 11.3).
FLOOR_NAMES = ('minimal', 'small', 'standard', 'full')
KEYS = (
    'frame_engine_input_mib',
    'frame_engine_pool_mib',
    'frame_engine_budget_mib',
    'frame_engine_lanes',
    'frame_engine_workers',
)
SETTINGS = ('input_mib', 'pool_mib', 'budget_mib', 'lanes', 'workers')
#: The free memory each profile's own models need (setup-openprocessor.sh _engine_need_gb).
MODELS_MIB = {'minimal': 8192, 'small': 10240, 'standard': 12288, 'full': 17408}
WORKING = (1024, 4096, 2048, 16, 16)
#: The ``library`` profile (a library-only install, no curation tier): eight workers each get the 64 MiB
#: window the largest first round needs (the region is split by the workers), the pool and budget hold one
#: photo of the largest frame with room to spare, and eight decode lanes.
LIBRARY = (512, 1536, 1024, 8, 8)
#: Region, pool cap, frame budget, lanes, workers: what the formulas below give for one photo of
#: ``POOL_SIZED_FOR_MEGAPIXELS`` (``_smallest_budget_mib``, ``_smallest_pool_mib``), and the
#: region that holds the largest first round the product sends (``_largest_first_round_bytes``).
SMALLEST = (64, 727, 630, 1, 1)
#: The documented overrun of the minimal profile's model budget by the engine at the smallest sizes
#: (gpu-sizing): context, region, pool cap and one decode lane's nvJPEG buffers (``_engine_mib``).
#: The context is a planning figure; the chapter 1 gate measured 730 MiB peak (gpu-sizing).
MINIMAL_ALLOWANCE_MIB = 2026
#: The 12 GB class starts 1 GiB under the 12 GiB the small profile's all-models figure was made for: a 12 GB card
#: with a display on it has about 12,200 MiB free. There the models that do not fit beside the engine load when a
#: call needs them, and idle ones are unloaded to make room.
SMALL_ALLOWANCE_MIB = 1024
SIZING_DOC = ROOT / 'docs-site' / 'docs' / 'deployment' / 'gpu-sizing.mdx'
RENDITIONS_GOLDEN = ROOT / 'engine/crates/frame_engine/tests/golden/renditions.json'
ENGINE_SRC = ROOT / 'engine' / 'crates' / 'frame_engine' / 'src'
#: The device bytes of the engine's own start-up weight sets, in the pool: 196,068 bytes were in
#: use beside one colour table in the 2026-11-19 gate log (gate row 3); rounded up to one MiB.
WEIGHTS_MIB = 1


def _read_const(path: str, pattern: str) -> int:
    m = re.search(pattern, (ENGINE_SRC / path).read_text())
    assert m, f'{pattern} not found in {path}'
    return int(m.group(1))


#: ``settings.rs`` default of ``OP_FRAME_ENGINE_MAX_MEGAPIXELS``: the largest photo the engine
#: decodes at all, so the largest one every profile's pool has to be able to hold.
POOL_SIZED_FOR_MEGAPIXELS = float(_read_const('settings.rs', r'max_megapixels: (\d+)\.0,'))


#: ``colour/classify.rs`` ``TABLE_ENTRIES`` entries of 3 bytes: one wide-gamut colour table.
COLOUR_TABLE_MIB = (
    (1 << _read_const('colour/classify.rs', r'TABLE_ENTRIES: usize = 1 << (\d+)')) * 3
) // lane_budget.MIB
#: ``settings.rs`` default of ``OP_FRAME_ENGINE_COLOUR_TABLES``.
DEFAULT_COLOUR_TABLES = _read_const('settings.rs', r'colour_tables: (\d+),')
#: The widest output of the shipped plans: the largest stored rendition (``derived_keys``); the
#: models take at most 960 (OCR detector) and the OCR's ``det_max_side`` 1920 applies to
#: ``det_limit`` ``min`` only.
WIDEST_OUTPUT = max(r.long_side for r in RENDITIONS)
SIDES = tuple(r.long_side for r in RENDITIONS)


def _fit_size(w: int, h: int, side: int) -> tuple[int, int]:
    """``geometry.rs`` ``fit_size``: Pillow ``thumbnail``'s size."""
    if w <= side and h <= side:
        return w, h
    aspect = w / h

    def pick(n: float, key: Callable[[float], float]) -> int:
        lo, hi = math.floor(n), math.ceil(n)
        return max(1, hi if key(hi) < key(lo) else lo)

    if aspect >= 1.0:
        return side, pick(side / aspect, lambda n: 0.0 if n == 0 else abs(aspect - side / n))
    return pick(side * aspect, lambda n: abs(aspect - n / side)), side


def _need_bytes(w: int, h: int, orientation: int, sides: tuple[int, ...]) -> int:
    """``photo/budget.rs`` ``need_bytes``: the decoded frame, twice while an EXIF tag other than 1
    is applied, or the frame and the resample scratch (``rows x widest output x 12``) when more."""
    frame = w * h * 3
    held = 2 * frame if orientation != 1 else frame
    ow, rows = (h, w) if 5 <= orientation <= 8 else (w, h)
    widths = [_fit_size(ow, rows, s)[0] for s in sides]
    return max(held, frame + rows * max(widths, default=0) * 12)


def _worst_photo_need_bytes(megapixels: float) -> int:
    """The largest ``need_bytes`` of any JPEG of at most ``megapixels`` under the shipped
    renditions, either orientation. The scratch grows with the rows, so a square photo is the
    worst (``test_the_worst_photo_of_the_sized_megapixels_is_square``)."""
    pixels = int(megapixels * 1e6)
    worst = 0
    for rows in range(WIDEST_OUTPUT, math.isqrt(pixels) + 1):
        w, h = pixels // rows, rows
        worst = max(worst, _need_bytes(w, h, 1, SIDES), _need_bytes(w, h, 6, SIDES))
        worst = max(worst, _need_bytes(h, w, 1, SIDES), _need_bytes(h, w, 6, SIDES))
    return worst


def _src_const(path: str, pattern: str) -> int:
    m = re.search(pattern, (ROOT / path).read_text(), re.M)
    assert m, f'{pattern} not found in {path}'
    return int(m.group(1))


def _widest_encoder_side() -> int:
    """The largest square input of an available row of the embedding catalogue (frame, crop or
    face encoder)."""
    rows = [
        line.split('\t')
        for line in (ROOT / 'examples/embedding/catalog.tsv').read_text().splitlines()
        if line and not line.startswith('#')
    ]
    head, body = rows[0], rows[1:]
    spec, status = head.index('input_spec'), head.index('status')
    return max(max(json.loads(r[spec])['image']['size']) for r in body if r[status] == 'available')


def _aligned(n: int) -> int:
    """``gpu_frame::slab::aligned``: every slice starts on a 256-byte boundary."""
    return -(-n // 256) * 256


def _largest_first_round_bytes() -> int:
    """The first round of model inputs of the largest plan the product sends: its inputs are staged together for one
    decode, so the region must hold them at once. The default count of ingest detectors at the
    largest input a profile accepts, the widest frame encoder, the face detector, and the text
    detector at its largest side (``det_limit`` ``min`` keeps a photo above ``det_side`` at its
    own size up to ``det_max_side``, so a square photo of at least that side is the worst; the
    photo's megapixels change nothing else, every other input is resized to a fixed size)."""
    detectors = _src_const('src/config/curation.py', r'ingest_max_detectors: int = (\d+)')
    detector_side = _src_const(
        'src/services/config_store/profile_field_checks.py', r"'input_size': \(\d+, (\d+)\)"
    )
    face_side = _src_const('src/services/engine_faces.py', r'^FACE_INPUT_SIZE = (\d+)')
    ocr_side = _src_const('src/domain/frame_engine_wire.py', r'^OCR_MAX_DET_SIDE = (\d+)')
    sides = [detector_side] * detectors + [_widest_encoder_side(), face_side, ocr_side]
    return sum(_aligned(3 * s * s) for s in sides)


def _largest_chunk_bytes() -> int:
    """The largest single input sent after the first round: a chunk of crops or faces at the widest
    encoder, or a batch of text lines at the recogniser's widest line."""
    side = _widest_encoder_side()
    batch = max(
        _src_const('src/services/engine_inference.py', r'^CROP_BATCH = (\d+)'),
        _src_const('src/services/engine_faces.py', r'^FACE_BATCH = (\d+)'),
    )
    lines = _src_const('src/domain/frame_engine_wire.py', r'^OCR_MAX_BATCH = (\d+)')
    line_bytes = (
        3
        * _read_const('branches/ocr/lines.rs', r'REC_HEIGHT: i64 = (\d+);')
        * _read_const('branches/ocr/mod.rs', r'REC_MAX_WIDTH: i64 = (\d+);')
    )
    return max(batch * 3 * side * side, lines * line_bytes)


def _smallest_budget_mib() -> int:
    """The worst photo's need plus the lane rule's headroom, whole MiB."""
    need = _worst_photo_need_bytes(POOL_SIZED_FOR_MEGAPIXELS)
    return math.ceil(need * (100 + lane_budget.HEADROOM_PERCENT) / 100 / lane_budget.MIB)


def _smallest_pool_mib() -> int:
    """The budget, the colour tables outside it, and the weight sets."""
    return _smallest_budget_mib() + DEFAULT_COLOUR_TABLES * COLOUR_TABLE_MIB + WEIGHTS_MIB


def _lane_mib(lanes: int) -> int:
    """nvJPEG buffers of ``lanes`` lanes that decoded a photo of the sized megapixels, outside the
    pool (``lane_budget.rs``)."""
    per_lane = math.ceil(
        lane_budget.SIZED_FOR_MEGAPIXELS * lane_budget.NVJPEG_BYTES_PER_MEGAPIXEL_PER_LANE
    )
    return math.ceil(lanes * per_lane / lane_budget.MIB)


SIZING_DOC = ROOT / 'docs-site' / 'docs' / 'deployment' / 'gpu-sizing.mdx'


def _profile(name: str) -> dict:
    return json.loads((PROFILES / f'{name}.json').read_text())


def _sizes(name: str) -> tuple[int, ...]:
    p = _profile(name)
    return tuple(p[key] for key in KEYS)


def _cli_gpu_mib(name: str) -> int:
    text = (ROOT / 'scripts' / 'lib' / 'cli_gpu.sh').read_text()
    m = re.search(rf'^{name}=(\d+)$', text, re.M)
    assert m
    return int(m.group(1))


def _engine_mib(sizes: tuple[int, ...]) -> int:
    """Context, region, pool cap and the decode lanes' nvJPEG buffers (outside the pool)."""
    region, pool, lanes = sizes[0], sizes[1], sizes[3]
    return _cli_gpu_mib('FRAME_ENGINE_CONTEXT_MIB') + region + pool + _lane_mib(lanes)


def _resident_mib(name: str) -> int:
    return _engine_mib(_sizes(name))


def _sh(script: str) -> str:
    libs = f'OP_SOURCE_ONLY=1 source "{ROOT}/setup-openprocessor.sh"; source "{ROOT}/scripts/lib/footprint.sh"'
    done = subprocess.run(
        ['bash', '-c', f'{libs}; {script}'],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return done.stdout.strip()


@pytest.mark.parametrize('name', NAMES)
def test_every_profile_sizes_the_engine_and_has_no_prep_instances(name: str) -> None:
    profile = _profile(name)
    assert 'gpu_image_prep_instances' not in profile
    assert 'ingest_gpu_decode' not in profile
    assert _sizes(name) == {'full': WORKING, 'library': LIBRARY}.get(name, SMALLEST)


def test_the_mirror_of_the_engines_frame_budget_rule_equals_its_goldens() -> None:
    """``_need_bytes`` is ``need_bytes`` of the engine: every row of its golden file (width,
    height, orientation, rendition sides, bytes) is reproduced."""
    rows = json.loads(RENDITIONS_GOLDEN.read_text())['need_bytes']
    assert len(rows) > 100
    for w, h, orientation, sides, want in rows:
        assert _need_bytes(w, h, orientation, tuple(sides)) == want, (w, h, orientation, sides)


def test_the_worst_photo_of_the_sized_megapixels_is_square() -> None:
    """The search in ``_worst_photo_need_bytes`` finds a photo within a few pixels of square, and
    no panorama or portrait of the same area needs more."""
    pixels = int(lane_budget.SIZED_FOR_MEGAPIXELS * 1e6)
    side = math.isqrt(pixels)
    square = _need_bytes(side, side, 6, SIDES)
    assert _worst_photo_need_bytes(lane_budget.SIZED_FOR_MEGAPIXELS) == square
    for w, h in ((6240, 4160), (4160, 6240), (8000, 3250), (3250, 8000), (26000, 1000)):
        assert w * h <= pixels
        assert max(_need_bytes(w, h, 1, SIDES), _need_bytes(w, h, 6, SIDES)) < square


@pytest.mark.parametrize('name', NAMES)
def test_every_profiles_pool_holds_the_largest_photo_the_engine_decodes(name: str) -> None:
    """One photo of ``POOL_SIZED_FOR_MEGAPIXELS`` with every branch fits whatever the profile: the
    frame budget covers its worst-shape need with the lane rule's headroom, and the pool holds that
    budget, the colour tables the engine's defaults allow (outside the budget) and the weight sets.
    The photo the engine refuses ``over_budget`` is then only one the person set a smaller budget for."""
    _region, pool, budget, _lanes, _workers = _sizes(name)
    need = _worst_photo_need_bytes(POOL_SIZED_FOR_MEGAPIXELS)
    assert budget * lane_budget.MIB * 100 >= need * (100 + lane_budget.HEADROOM_PERCENT)
    assert pool >= budget + DEFAULT_COLOUR_TABLES * COLOUR_TABLE_MIB + WEIGHTS_MIB


@pytest.mark.parametrize('name', NAMES)
def test_every_profiles_region_holds_the_largest_first_round_and_chunk_the_product_sends(
    name: str,
) -> None:
    """A photo stages its first round of inputs together and every later chunk alone; one that
    does not fit the region even with the region to itself answers ``over_budget``
    (``engine/crates/frame_engine/src/photo/calls.rs``). With one worker the window is the whole region,
    so the region alone must hold the largest first round and the largest chunk of a plan the
    product sends. The smallest region is that need rounded up to a power of two."""
    region_mib, _pool, _budget, _lanes, workers = _sizes(name)
    region = region_mib * lane_budget.MIB
    need = max(_largest_first_round_bytes(), _largest_chunk_bytes())
    assert region >= need
    if name != 'full':
        # The window of a photo is the region over the workers (``engine/mod.rs``): it is the smallest power of
        # two that holds the need, so a photo's first round is staged together whatever the worker count.
        assert region % workers == 0
        assert region // workers == 1 << (need - 1).bit_length()


@pytest.mark.parametrize('name', ['micro', 'minimal', 'small', 'standard'])
def test_the_smallest_sizes_are_what_the_formulas_give_with_one_lane_and_one_worker(
    name: str,
) -> None:
    region, pool, budget, lanes, workers = _sizes(name)
    assert (lanes, workers) == (1, 1)
    assert (region, pool, budget) == (SMALLEST[0], _smallest_pool_mib(), _smallest_budget_mib())


def test_the_lane_mib_in_cli_gpu_is_the_lane_rule() -> None:
    assert _cli_gpu_mib('FRAME_ENGINE_LANE_MIB') == _lane_mib(1)


@pytest.mark.parametrize('name', NAMES)
def test_the_engine_starts_with_the_profile_sizes(name: str) -> None:
    """Each size is a value the engine's settings accept (its range, an integer)."""
    for field, value in zip(SETTINGS, _sizes(name), strict=True):
        limits = SETTING_RANGES[field]
        assert limits['kind'] == 'int'
        assert limits['lo'] <= value <= limits['hi'], f'{field}={value}'


@pytest.mark.parametrize('name', FLOOR_NAMES)
def test_the_engine_at_the_profile_sizes_fits_beside_the_models_on_the_profiles_smallest_card(
    name: str,
) -> None:
    """The least free memory the installer picks the profile for (``_profile_for_free_mib``;
    minimal: what its models need, ``_engine_need_gb``) holds the models and the engine, except
    the documented allowances on minimal and small."""
    floor_mib = {
        'minimal': int(_sh('_engine_need_gb minimal')) * 1024,
        'small': int(_sh('_profile_min_free_mib small')),
        'standard': 16 * 1024,
        'full': int(_sh('_profile_min_free_mib full')),
    }
    assert _sh(f'_profile_for_free_mib {floor_mib[name]}') == name
    allowance = {'minimal': MINIMAL_ALLOWANCE_MIB, 'small': SMALL_ALLOWANCE_MIB}.get(name, 0)
    assert MODELS_MIB[name] + _resident_mib(name) <= floor_mib[name] + allowance


def test_micro_is_the_tiny_footprints_profile_and_runs_one_lane_one_worker() -> None:
    """The tiny footprint writes ``micro`` (``footprint_gpu_profile``) and the profile exists with the
    smallest engine sizes; its lanes need no card arithmetic because one lane is the minimum."""
    done = subprocess.run(
        ['bash', '-c', f'source "{ROOT}/scripts/lib/footprint.sh"; footprint_gpu_profile tiny 4'],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert done.stdout.strip() == _profile('micro')['name'] == 'micro'
    assert _sizes('micro') == SMALLEST


def test_the_minimal_overrun_is_the_engines_working_size_and_is_documented() -> None:
    over = (
        MODELS_MIB['minimal']
        + _resident_mib('minimal')
        - int(_sh('_engine_need_gb minimal')) * 1024
    )
    assert 0 < over <= MINIMAL_ALLOWANCE_MIB
    text = ' '.join(SIZING_DOC.read_text().split())
    assert f'{over} MiB' in text
    assert 'about 2 GB over' in text


@pytest.mark.parametrize('name', NAMES)
def test_the_setup_mirror_equals_the_profile_file(name: str) -> None:
    assert tuple(int(v) for v in _sh(f'_frame_engine_sizes_for_profile {name}').split()) == (
        _sizes(name)
    )


@pytest.mark.parametrize('name', FLOOR_NAMES)
def test_each_profiles_lanes_are_what_the_lane_arithmetic_gives(name: str) -> None:
    """One lane at the smallest sizes; else what fits on the profile's smallest card beside its
    models (``frame_engine_lane_budget.profile_lanes``), at most the cap."""
    profile = _profile(name)
    floor_mib = int(_sh(f'_profile_min_free_mib {name}'))
    want = lane_budget.profile_lanes(
        _sizes(name) == WORKING,
        floor_mib,
        MODELS_MIB[name],
        profile['frame_engine_input_mib'],
        profile['frame_engine_pool_mib'],
    )
    assert profile['frame_engine_lanes'] == want


def test_the_library_lanes_fit_the_smallest_card_that_gets_the_profile() -> None:
    """``library`` replaces ``standard`` and ``full`` (16 GB free and up) when the install has no curation tier;
    its eight lanes are what the lane arithmetic gives on 16 GB free beside the library models (5,120 MiB, the
    installer's ``_engine_need_gb library``), capped at the profile's own count."""
    profile = _profile('library')
    models = int(_sh('_engine_need_gb library')) * 1024
    want = lane_budget.profile_lanes(
        True,
        16 * 1024,
        models,
        profile['frame_engine_input_mib'],
        profile['frame_engine_pool_mib'],
    )
    assert want >= profile['frame_engine_lanes'] == LIBRARY[3]


@pytest.mark.parametrize('name', NAMES)
def test_every_profile_names_its_vram_budget_and_the_docs_table_repeats_it(name: str) -> None:
    """``vram_budget_mib`` is the engine's own memory the profile is held to (``gpu_memory_budget.py``); the
    gpu-sizing page lists the same number, so the installer, the page and the gate read one figure."""
    budget = _profile(name)['vram_budget_mib']
    assert isinstance(budget, int)
    assert budget >= 1024
    assert f'| `{name}` | {budget:,} |' in SIZING_DOC.read_text()


def test_the_library_budget_is_the_plan_figure_and_below_the_project_profiles() -> None:
    budgets = {name: _profile(name)['vram_budget_mib'] for name in NAMES}
    assert budgets['library'] == 5120
    assert budgets['library'] < budgets['full']


def test_the_full_profiles_memory_does_not_lower_its_lanes() -> None:
    free = (40 * 1024 - MODELS_MIB['full'] - lane_budget.CONTEXT_MIB - 1024) * lane_budget.MIB
    fit = lane_budget.lanes_that_fit(free, 4096 * lane_budget.MIB, lane_budget.SIZED_FOR_MEGAPIXELS)
    assert fit.fits
    assert fit.lanes >= lane_budget.PROFILE_LANE_CAP


def test_a_card_without_room_gets_the_minimum_and_says_so() -> None:
    fit = lane_budget.lanes_that_fit(10 * lane_budget.MIB, 4096 * lane_budget.MIB, 26.0)
    assert (fit.lanes, fit.fits) == (1, False)


def _asserts_one_story(text: str) -> list[str]:
    """What gpu-sizing must say, as the failures of a text that does not."""
    text = ' '.join(text.split())
    wanted = {
        'every photo goes through the engine': 'Every photo of an ingest goes through the frame engine'
        in text,
        'no claim that the engine is not called': 'never called' not in text
        and 'GPU decode off' not in text,
        'the smallest sizes': f'frame budget {SMALLEST[2]} MiB, pool cap {SMALLEST[1]} MiB' in text,
        'the measured engine share': '312 MiB idle and 730 MiB at its peak' in text,
    }
    return [what for what, ok in wanted.items() if not ok]


def test_gpu_sizing_tells_the_story_of_the_frame_engine_page() -> None:
    """``operations/frame-engine.mdx`` says every ingest photo goes through the engine; gpu-sizing
    says the same, with the sizes of the profile files."""
    assert _asserts_one_story(SIZING_DOC.read_text()) == []
