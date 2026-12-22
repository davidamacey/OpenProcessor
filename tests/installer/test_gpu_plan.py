"""recommend_plan table tests (installer plan section 2.1, owner answers 11.1).

GPUs are given the way gpu_normalize emits them: "index total_mib used_mib".
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import dry
from installer_harness import REPO_ROOT, SCRIPT


if TYPE_CHECKING:
    from installer_harness import Shimmed


LIB = REPO_ROOT / 'scripts' / 'lib' / 'vlm_catalog.sh'
# the libraries model_setup.sh sources before the installer calls recommend_plan
EXPORT_LIBS = ' '.join(
    f'source "{REPO_ROOT / "scripts" / "lib" / name}";'
    for name in ('model_groups.sh', 'footprint.sh')
)


def gb(n: int) -> int:
    return n * 1024


def plan(
    gpus: list[tuple[int, int, int]], tiers: str = '', *opts: str
) -> tuple[int, dict[str, str], list[str]]:
    lines = '\n'.join(f'{i} {t} {u}' for i, t, u in gpus)
    quoted = ' '.join(f"'{o}'" for o in opts)
    result = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; source "{LIB}"; {EXPORT_LIBS} '
                f'recommend_plan "$1" "$2" {quoted}'
            ),
            '_',
            lines,
            tiers,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ},
    )
    keys = [ln.split('=', 1)[0] for ln in result.stdout.splitlines() if not ln.startswith('warn=')]
    dupes = [k for k, c in Counter(keys).items() if c > 1]
    assert not dupes, f'keys emitted more than once: {dupes}'
    kv = dict(ln.split('=', 1) for ln in result.stdout.splitlines() if not ln.startswith('warn='))
    warns = [ln[5:] for ln in result.stdout.splitlines() if ln.startswith('warn=')]
    return result.returncode, kv, warns


def test_zero_gpus_refused() -> None:
    rc, kv, _ = plan([])
    assert rc == 1
    assert 'no NVIDIA GPU' in kv['refuse']


def test_7gb_refused_unless_forced() -> None:
    rc, kv, _ = plan([(0, gb(7), 0)])
    assert rc == 1
    assert '8 GB' in kv['refuse']
    rc, kv, warns = plan([(0, gb(7), 0)], '', 'force=1')
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'minimal'
    assert kv['tiers'] == 'core'
    assert any('--force' in w for w in warns)


def test_10gb_is_minimal_core_without_segmenter_or_local_vlm() -> None:
    rc, kv, _ = plan([(0, gb(10), 0)])
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'minimal'
    assert kv['recommended_tiers'] == 'core,curation'
    rc, kv, _ = plan([(0, gb(10), 0)], 'core curation segmenter')
    assert rc == 1
    assert '12 GB' in kv['refuse']
    rc, kv, _ = plan([(0, gb(10), 0)], 'core curation vlm')
    assert rc == 1
    assert 'no tested catalog entry' in kv['refuse']


@pytest.mark.parametrize(
    ('total_gb', 'profile'),
    [
        (8, 'minimal'),
        (10, 'minimal'),
        (11, 'small'),
        (12, 'small'),
        (14, 'small'),
        (15, 'small'),
        (16, 'standard'),
    ],
)
def test_the_profile_follows_the_free_vram_of_a_single_card(total_gb: int, profile: str) -> None:
    rc, kv, _ = plan([(0, gb(total_gb), 0)], '', 'force=1')
    assert rc == 0
    assert kv['GPU_PROFILE'] == profile


@pytest.mark.parametrize('opts', [(), ('footprint=small',)])
@pytest.mark.parametrize(('used_mib', 'profile'), [(82, 'small'), (1025, 'minimal')])
def test_the_12gb_class_is_read_in_mib_not_in_whole_gib(
    used_mib: int, profile: str, opts: tuple[str, ...]
) -> None:
    """A display holds 82 MiB of a 12 GB card: 12,206 MiB free is 11 whole GiB and still the 12 GB class
    (at least 11,264 MiB free); 11,263 MiB free is below it."""
    rc, kv, _ = plan([(0, gb(12), used_mib)], '', 'force=1', *opts)
    assert rc == 0
    assert kv['GPU_PROFILE'] == profile


@pytest.mark.parametrize('engine_card', [0, 1])
def test_the_12gb_class_is_the_same_on_a_two_card_host(engine_card: int) -> None:
    cards = [(0, gb(12), 82), (1, gb(12), 82)]
    cards[1 - engine_card] = (1 - engine_card, gb(48), 0)
    rc, kv, _ = plan(cards)
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == str(engine_card)
    assert kv['GPU_PROFILE'] == 'small'


@pytest.mark.parametrize('opts', [(), ('footprint=small',), ('footprint=standard',)])
@pytest.mark.parametrize(
    ('tiers', 'planned'),
    [
        ('', 'core,curation'),
        ('core curation cropwright render', 'core,curation,cropwright,render'),
        ('core cropwright render', 'core,cropwright,render'),
    ],
)
@pytest.mark.parametrize(('encoder', 'crop'), [('', '224'), ('pe', '224'), ('', '336')])
def test_the_12gb_class_keeps_curation_and_the_pe_encoder(
    opts: tuple[str, ...], tiers: str, planned: str, encoder: str, crop: str
) -> None:
    """12,206 MiB free is the small class. Its models load on demand, so the tier and encoder gates do not
    ask for all of them and the PE encoders at once: no tier is refused and MobileCLIP is never asked for."""
    rc, kv, _ = plan([(0, gb(12), 82)], tiers, f'encoder={encoder}', f'crop_size={crop}', *opts)
    assert rc == 0, kv.get('refuse')
    assert kv['GPU_PROFILE'] == 'small'
    assert kv['tiers'] == planned
    assert kv['ENCODER_SETS'] == 'pe'
    assert kv['ENCODER'] == 'pe'


def test_a_12gb_card_with_other_users_gets_the_core_profile() -> None:
    rc, kv, _ = plan([(0, gb(12), gb(3))], '', 'force=1')
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'minimal'


def test_the_small_profile_exists_and_matches_the_build_floor() -> None:
    data = _profile_json('small')
    assert data['instance_count'] == 1
    assert data['models'] == 'all'
    assert data['max_batch_size'] <= _profile_json('standard')['max_batch_size']


def test_14gb_offers_one_segmenter_instance_but_does_not_recommend_it() -> None:
    rc, kv, _ = plan([(0, gb(14), 0)])
    assert 'segmenter' not in kv['recommended_tiers']
    rc, kv, _ = plan([(0, gb(14), 0)], 'core curation segmenter')
    assert rc == 0
    assert 'SEGMENTER_INSTANCES' not in kv


def test_24gb_single_card_gets_no_unverified_vlm_automatically() -> None:
    rc, kv, warns = plan([(0, gb(24), 0)])
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'standard'
    assert kv['recommended_tiers'] == 'core,curation,segmenter'
    assert kv['VLM_CATALOG_ID'] == ''
    assert any('local VLM not offered' in w for w in warns)


def test_24gb_explicit_unverified_vlm_needs_force_and_warns() -> None:
    rc, kv, _ = plan([(0, gb(24), 0)], 'core curation vlm', 'vlm_id=qwen2.5-vl-7b-awq')
    assert rc == 1
    assert '--force' in kv['refuse']
    rc, kv, warns = plan(
        [(0, gb(24), 0)], 'core curation vlm', 'vlm_id=qwen2.5-vl-7b-awq', 'force=1'
    )
    assert rc == 0
    assert kv['VLM_CATALOG_ID'] == 'qwen2.5-vl-7b-awq'
    assert kv['vlm_status'] == 'to_verify'
    assert any('unverified/experimental' in w for w in warns)
    assert any('shares GPU 0 with the engine' in w for w in warns)


def test_unknown_vlm_id_refused() -> None:
    rc, kv, _ = plan([(0, gb(48), 0)], 'core curation vlm', 'vlm_id=nope')
    assert rc == 1
    assert 'not in the VLM catalog' in kv['refuse']


def test_36gb_has_no_trainer_by_default_and_picks_the_smaller_tested_vlm() -> None:
    rc, kv, _ = plan([(0, gb(36), 0)])
    assert rc == 0
    assert 'trainer' not in kv['recommended_tiers']
    assert kv['VLM_CATALOG_ID'] == 'qwen3-vl-4b'
    assert kv['vlm_status'] == 'tested'


def test_48gb_single_card_picks_the_tested_vlm_after_frame_engine_and_segmenter() -> None:
    rc, kv, warns = plan([(0, 49140, 0)])
    assert rc == 0
    assert kv['VLM_CATALOG_ID'] == 'gemma-4-e4b'
    assert kv['vlm_status'] == 'tested'
    assert kv['vlm_available_gb'] == str(47 - 12 - 2 - 2)
    assert kv['VLM_GPU_MEMORY_UTILIZATION'] == '0.42'
    assert kv['recommended_tiers'] == 'core,curation,segmenter,vlm'
    assert any('shares GPU 0' in w for w in warns)


def test_48gb_trainer_warns_about_train_mode() -> None:
    rc, _, warns = plan([(0, 49140, 0)], 'core curation segmenter vlm trainer')
    assert rc == 0
    assert any('train-mode on' in w for w in warns)


def test_used_vram_is_subtracted_and_reported() -> None:
    rc, kv, warns = plan([(0, 49140, gb(20))])
    assert rc == 0
    assert kv['VLM_CATALOG_ID'] == ''
    assert any('GPU 0: 41% of its VRAM is already in use' in w for w in warns)


def test_two_gpus_12_and_48() -> None:
    rc, kv, warns = plan([(0, gb(12), 0), (1, 49140, 0)], 'core curation segmenter vlm trainer')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == kv['API_GPU_ID'] == '0'
    assert kv['VLM_GPU_ID'] == kv['SEGMENTER_GPU_ID'] == '1'
    assert kv['OP_TRAIN_GPU_ORDER'] == kv['EVALUATOR_GPU_ID'] == kv['MEDIA_GPU_ID'] == '1'
    assert kv['VLM_CATALOG_ID'] == 'gemma-4-e4b'
    assert any('train-mode' in w for w in warns)


def test_two_gpus_both_48() -> None:
    rc, kv, _ = plan([(0, 49140, 0), (1, 49140, 0)], 'core curation segmenter vlm trainer')
    assert rc == 0
    assert (
        kv['FRAME_ENGINE_GPU_ID'],
        kv['SEGMENTER_GPU_ID'],
        kv['OP_TRAIN_GPU_ORDER'],
        kv['VLM_GPU_ID'],
    ) == ('0', '0', '0', '1')
    assert kv['vlm_available_gb'] == '47'
    assert kv['GPU_PROFILE'] == 'full'


def test_three_gpus_shaped_like_this_host() -> None:
    rc, kv, _ = plan(
        [(0, 49140, 0), (1, 12288, 0), (2, 49140, 0)], 'core curation segmenter vlm trainer'
    )
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == '1'
    assert kv['VLM_GPU_ID'] == '0'
    assert kv['SEGMENTER_GPU_ID'] == kv['OP_TRAIN_GPU_ORDER'] == kv['EVALUATOR_GPU_ID'] == '2'
    assert kv['MEDIA_GPU_ID'] == '2'
    assert kv['GPU_PROFILE'] == 'small'
    assert kv['OP_GPU_ALLOWED_IDS'] == '0,1,2'
    assert kv['VLM_GPU_TOTAL_MIB'] == str(48 * 1024)


def test_three_gpus_vlm_prefers_the_largest_with_more_free() -> None:
    rc, kv, _ = plan([(0, 49140, gb(30)), (1, 12288, 0), (2, 49140, 0)], 'core curation vlm')
    assert rc == 0
    assert kv['VLM_GPU_ID'] == '2'
    assert kv['SEGMENTER_GPU_ID'] == '0'


def test_gpu_plan_override_and_its_validation() -> None:
    rc, kv, _ = plan(
        [(0, 49140, 0), (1, 12288, 0), (2, 49140, 0)],
        'core curation vlm',
        'gpu_plan=engine=2,vlm=0',
    )
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == '2'
    assert kv['VLM_GPU_ID'] == '0'
    rc, kv, _ = plan([(0, 49140, 0)], '', 'gpu_plan=engine=5')
    assert rc == 1
    assert 'no GPU with index 5' in kv['refuse']
    rc, kv, _ = plan([(0, 49140, 0)], '', 'gpu_plan=bogus=0')
    assert rc == 1
    assert 'unknown key' in kv['refuse']


def test_the_library_only_plan_builds_on_a_12gb_card_without_force() -> None:
    # MobileCLIP2-S2 only (no PE): the biggest build left is OCR, far under the old 16 GB floor.
    gpus = [(0, 49140, 0), (1, 12288, 577), (2, 49140, 0)]
    rc, kv, _ = plan(gpus, 'core cropwright render', 'gpu_plan=engine=1', 'encoder=mobileclip')
    assert rc == 0, kv
    assert kv['FRAME_ENGINE_GPU_ID'] == kv['API_GPU_ID'] == '1'


def test_the_gate_card_builds_ocr_on_the_minimal_profile_without_force() -> None:
    """12 GB card with 9 GB free, `--profile minimal --gpu-plan frame_engine=1 --encoder mobileclip`: the
    OCR group is still built and the plan is accepted (it was refused for OCR's 10 GB floor)."""
    rc, kv, _ = plan(
        [(1, gb(12), gb(3))],
        'core cropwright render',
        'gpu_plan=engine=1',
        'profile=minimal',
        'encoder=mobileclip',
    )
    assert rc == 0, kv
    assert (kv['GPU_PROFILE'], kv['FRAME_ENGINE_GPU_ID']) == ('minimal', '1')
    groups = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; {EXPORT_LIBS} '
                'OP_CORE_ENCODER=mobileclip GPU_PROFILE=minimal model_setup_groups_for_tiers core'
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.split()
    assert 'ocr' in groups


def test_a_refused_plan_still_prints_the_profile_and_the_card() -> None:
    """A plan refused after the placement names the card and profile it refused, not empty keys."""
    done = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; source "{LIB}"; {EXPORT_LIBS} '
                f'p="$(recommend_plan "0 {gb(12)} {gb(3)}" "core curation" gpu_plan=engine=0 '
                'profile=standard encoder=pe)" || true; print_gpu_plan "$p" 2>&1'
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert re.search(r'^  GPU_PROFILE +standard$', done.stdout, re.MULTILINE), done.stdout
    assert re.search(r'^  FRAME_ENGINE_GPU_ID +0$', done.stdout, re.MULTILINE), done.stdout


def test_explicit_frame_engine_on_a_big_card_is_not_refused() -> None:
    rc, _kv, _ = plan(
        [(0, 49140, 0), (1, 12288, 0), (2, 49140, 0)], 'core curation', 'gpu_plan=engine=2'
    )
    assert rc == 0


def test_automatic_plan_places_the_engine_on_the_smallest_card_that_fits() -> None:
    rc, kv, _ = plan([(0, 49140, 0), (1, gb(12), gb(3)), (2, 49140, 0)], 'core curation')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == '1'


def test_remote_vlm_is_never_recommended_as_local() -> None:
    rc, kv, _ = plan([(0, 49140, 0)], '', 'remote=1')
    assert rc == 0
    assert 'vlm' not in kv['recommended_tiers'].split(',')


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ('0, NVIDIA RTX A6000, 49140, 1234, 8.6', '0 49140 1234'),
        ('3, Weird, Name, With, Commas, 12288, 10, 8.6', '3 12288 10'),
        ('1, NVIDIA GeForce RTX 3080 Ti, 12288 MiB, 5 MiB, 8.6', '1 12288 5'),
    ],
)
def test_gpu_normalize_parses_from_the_right(row: str, expected: str) -> None:
    result = subprocess.run(
        [
            'bash',
            '-c',
            f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; printf "%s\\n" "$1" | gpu_normalize',
            '_',
            row,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == expected


def test_nvidia_smi_is_queried_without_units() -> None:
    assert '--format=csv,noheader,nounits' in SCRIPT.read_text()


THREE_GPUS = [(0, 49140, 0), (1, 12288, 0), (2, 49140, 0)]


def test_frame_engine_plan_may_list_several_gpus_for_the_pe_encoder() -> None:
    rc, kv, _ = plan(THREE_GPUS, 'core curation', 'gpu_plan=engine=2+0')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == '0,2'
    assert kv['API_GPU_ID'] == '0'


def test_the_lowest_listed_gpu_is_the_primary_card() -> None:
    rc, kv, _ = plan(THREE_GPUS, 'core curation', 'gpu_plan=engine=2+1+0')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == '0,1,2'
    assert kv['API_GPU_ID'] == '0'


def test_a_listed_pe_gpu_that_does_not_exist_is_refused() -> None:
    rc, kv, _ = plan(THREE_GPUS, 'core curation', 'gpu_plan=engine=0+7')
    assert rc == 1
    assert 'no GPU with index 7' in kv['refuse']


def test_a_gpu_listed_twice_is_refused() -> None:
    rc, kv, _ = plan(THREE_GPUS, 'core curation', 'gpu_plan=engine=0+0')
    assert rc == 1
    assert 'listed twice' in kv['refuse']


def test_a_pe_gpu_without_room_for_an_encoder_is_refused_unless_forced() -> None:
    busy = [(0, 49140, 0), (1, 12288, gb(11)), (2, 49140, 0)]
    rc, kv, _ = plan(busy, 'core curation', 'gpu_plan=engine=0+1')
    assert rc == 1
    assert 'GPU 1' in kv['refuse']
    assert 'PE encoder' in kv['refuse']
    rc, kv, warns = plan(busy, 'core curation', 'gpu_plan=engine=0+1', 'force=1')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == '0,1'
    assert any('PE encoder' in w for w in warns)


def test_a_vlm_on_a_pe_gpu_has_the_encoder_subtracted_from_its_budget() -> None:
    _, alone, _ = plan(THREE_GPUS, 'core curation vlm', 'gpu_plan=engine=0,vlm=2')
    rc, shared, warns = plan(THREE_GPUS, 'core curation vlm', 'gpu_plan=engine=0+2,vlm=2')
    assert rc == 0
    assert int(shared['vlm_available_gb']) == int(alone['vlm_available_gb']) - 2
    assert any('PE encoder' in w and 'GPU 2' in w for w in warns)


def test_one_gpu_stays_a_plain_id() -> None:
    rc, kv, _ = plan(THREE_GPUS, 'core curation', 'gpu_plan=engine=2')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == kv['API_GPU_ID'] == '2'


def _cli_gpu_mib(name: str) -> int:
    text = (REPO_ROOT / 'scripts' / 'lib' / 'cli_gpu.sh').read_text()
    found = re.search(rf'^{name}=(\d+)$', text, re.M)
    assert found is not None
    return int(found.group(1))


def _engine_mib(region: int, pool: int, lanes: int) -> int:
    """The frame engine on the frame engine card: its context and one lane's buffers
    (scripts/lib/cli_gpu.sh), region, pool cap and the lanes."""
    return (
        _cli_gpu_mib('FRAME_ENGINE_CONTEXT_MIB')
        + region
        + pool
        + lanes * _cli_gpu_mib('FRAME_ENGINE_LANE_MIB')
    )


def _profile_json(name: str) -> dict:
    return json.loads((REPO_ROOT / 'config_templates' / 'profiles' / f'{name}.json').read_text())


def _planned_frame_engine_mib(kv: dict[str, str]) -> int:
    """Models plus the frame engine at the sizes the plan writes, on the frame engine card (#373)."""
    profile = kv['GPU_PROFILE']
    models = {'minimal': 8192, 'small': 10240, 'standard': 12288, 'full': 17408}[profile]
    region = int(kv['OP_FRAME_ENGINE_INPUT_MIB'])
    return models + _engine_mib(
        region, int(kv['OP_FRAME_ENGINE_POOL_MIB']), int(kv['OP_FRAME_ENGINE_LANES'])
    )


HOSTS = {
    '1x16': [(0, gb(16), 0)],
    '1x24': [(0, gb(24), 0)],
    '1x32': [(0, gb(32), 0)],
    '1x40': [(0, 40960, 0)],
    '1x48': [(0, 49140, 0)],
    '2x24': [(0, gb(24), 0), (1, gb(24), 0)],
    '2x32': [(0, gb(32), 0), (1, gb(32), 0)],
    '2x48': [(0, 49140, 0), (1, 49140, 0)],
    '3x24': [(0, gb(24), 0), (1, gb(24), 0), (2, gb(24), 0)],
    '3x(48,12,48)': [(0, 49140, 0), (1, 12288, 0), (2, 49140, 0)],
    '1x12': [(0, gb(12), 0)],
}


@pytest.mark.parametrize('host', sorted(HOSTS))
def test_the_planned_frame_engine_footprint_fits_the_frame_engine_card(host: str) -> None:
    rc, kv, _ = plan(HOSTS[host])
    assert rc == 0
    tri = int(kv['FRAME_ENGINE_GPU_ID'])
    free_mib = next(t - u for i, t, u in HOSTS[host] if i == tri)
    assert _planned_frame_engine_mib(kv) <= free_mib, kv['GPU_PROFILE']


@pytest.mark.parametrize(
    ('host', 'profile'),
    [
        ('1x12', 'small'),
        ('1x24', 'standard'),
        ('1x32', 'standard'),
        ('1x40', 'standard'),
        ('1x48', 'standard'),
        ('2x24', 'standard'),
        ('2x32', 'standard'),
        ('2x48', 'full'),
        ('3x24', 'standard'),
    ],
)
def test_full_needs_the_card_that_holds_the_working_engine(host: str, profile: str) -> None:
    rc, kv, _ = plan(HOSTS[host])
    assert rc == 0
    assert kv['GPU_PROFILE'] == profile


def test_the_full_threshold_is_the_models_plus_the_working_engine() -> None:
    done = subprocess.run(
        ['bash', '-c', f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; _profile_min_free_mib full'],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    floor_mib = int(done.stdout.strip())
    full = _profile_json('full')
    need = 17408 + _engine_mib(
        full['frame_engine_input_mib'],
        full['frame_engine_pool_mib'],
        full['frame_engine_lanes'],
    )
    assert need <= floor_mib


@pytest.mark.parametrize('size', ['', '224'])
@pytest.mark.parametrize('total_mib', [10240, 11008, 12288])
def test_the_default_crop_size_keeps_curation_on_a_10_to_12gb_card(
    size: str, total_mib: int
) -> None:
    rc, kv, _ = plan([(0, total_mib, 0)], '', f'crop_size={size}')
    assert rc == 0
    assert kv['recommended_tiers'] == 'core,curation'


@pytest.mark.parametrize('total_mib', [10240, 11008])
def test_the_336_crop_encoder_costs_a_gb_and_a_10_to_12gb_card_loses_the_curation_tier(
    total_mib: int,
) -> None:
    """Frame 1536 + crop 1024 MiB is 3 GB in the whole-GB gate (2 GB at 224): the honest outcome
    is that these cards recommend core only and refuse an explicit curation request."""
    rc, kv, _ = plan([(0, total_mib, 0)], '', 'crop_size=336')
    assert rc == 0
    assert kv['recommended_tiers'] == 'core'
    rc, kv, _ = plan([(0, total_mib, 0)], 'core curation', 'crop_size=336')
    assert rc == 1


@pytest.mark.parametrize('total_gb', [16, 24, 48])
def test_the_336_crop_encoder_changes_no_tier_on_a_16gb_or_larger_card(total_gb: int) -> None:
    same = plan([(0, gb(total_gb), 0)], '', 'crop_size=224')[1]['recommended_tiers']
    assert plan([(0, gb(total_gb), 0)], '', 'crop_size=336')[1]['recommended_tiers'] == same


def test_an_unsupported_crop_size_refuses_the_plan() -> None:
    rc, kv, _ = plan([(0, gb(24), 0)], '', 'crop_size=300')
    assert rc == 1
    assert 'PE_CROP_SIZE must be 224 or 336' in kv['refuse']


def printed_plan(gpus: list[tuple[int, int, int]], tiers: str = '', *opts: str) -> str:
    """Everything print_gpu_plan prints for the plan these cards and tiers give."""
    lines = '\n'.join(f'{i} {t} {u}' for i, t, u in gpus)
    quoted = ' '.join(f"'{o}'" for o in opts)
    done = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; source "{LIB}"; {EXPORT_LIBS} '
                f'p="$(recommend_plan "$1" "$2" {quoted})" || exit 1; print_gpu_plan "$p" 2>&1'
            ),
            '_',
            lines,
            tiers,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def off_line(gpus: list[tuple[int, int, int]], tiers: str = '', *opts: str) -> str:
    """The `  OFF  ...` line print_gpu_plan prints for the plan these cards and tiers give."""
    printed = printed_plan(gpus, tiers, *opts)
    found = [ln for ln in printed.splitlines() if ln.startswith('  OFF  ')]
    assert len(found) == 1, printed
    return found[0]


def test_minimal_profile_lists_the_ocr_models_and_the_off_line_never_names_ocr() -> None:
    """Ruling O1 (26 Nov): OCR is installed on every profile (the library plan runs it for every photo)."""
    models = _profile_json('minimal')['models']
    assert {'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'} <= set(models)
    for name in ('small', 'standard', 'full'):
        assert _profile_json(name)['models'] == 'all'
    assert 'ocr' not in off_line([(0, gb(10), 0)], 'core')


def test_the_off_line_names_every_tier_a_library_only_install_leaves_out() -> None:
    line = off_line([(0, 49140, 0), (1, 49140, 0)], 'core render')
    for item in ('curation (tier off)', 'vlm (tier off)', 'trainer (tier off)'):
        assert item in line
    assert 'segmenter (tier off)' in line
    assert 'ocr' not in line


@pytest.mark.parametrize(
    ('tiers', 'gpus'),
    [
        ('core cropwright', [(0, gb(12), 0)]),
        ('core cropwright render', [(0, gb(24), 0)]),
        ('core cropwright render', [(0, 49140, 0)]),
    ],
)
def test_the_off_line_names_what_core_cropwright_leaves_out(
    tiers: str, gpus: list[tuple[int, int, int]]
) -> None:
    line = off_line(gpus, tiers, 'force=1')
    for item in (
        'curation (tier off)',
        'segmenter (tier off)',
        'vlm (tier off)',
        'trainer (tier off)',
    ):
        assert item in line


PROJECT_SERVICE_KEYS = (
    'SEGMENTER_GPU_ID',
    'VLM_GPU_ID',
    'VLM_CATALOG_ID',
    'vlm_available_gb',
    'OP_TRAIN_GPU_ORDER',
)


@pytest.mark.parametrize('card_gb', [12, 24, 48])
def test_the_printed_plan_for_core_cropwright_render_has_no_project_service_line(
    card_gb: int,
) -> None:
    printed = printed_plan([(0, gb(card_gb), 0)], 'core cropwright render', 'force=1')
    for key in PROJECT_SERVICE_KEYS:
        assert key not in printed, (key, printed)
    assert 'FRAME_ENGINE_GPU_ID' in printed
    assert 'GPU_PROFILE' in printed


def test_the_printed_plan_names_a_project_service_only_when_its_tier_is_on() -> None:
    cards = [(0, 49140, 0), (1, 49140, 0)]
    everything = printed_plan(cards, 'core curation segmenter vlm trainer cropwright')
    for key in PROJECT_SERVICE_KEYS:
        assert key in everything, key
    only_vlm = printed_plan(cards, 'core curation vlm')
    assert 'VLM_GPU_ID' in only_vlm
    assert 'SEGMENTER_GPU_ID' not in only_vlm
    assert 'OP_TRAIN_GPU_ORDER' not in only_vlm


def _mem_lines(printed: str) -> dict[str, str]:
    rows = [ln[len('  MEM  ') :] for ln in printed.splitlines() if ln.startswith('  MEM  ')]
    return {r.split(':', 1)[0]: r.split(':', 1)[1].strip() for r in rows}


def _table(call: str) -> str:
    """What the installer's own table function answers (no second copy of the numbers here)."""
    done = subprocess.run(
        ['bash', '-c', f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; {call}'],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return done.stdout.strip()


@pytest.mark.parametrize(
    ('card_gb', 'tiers', 'profile'),
    [
        (12, 'core cropwright render', 'small'),
        (24, 'core cropwright render', 'library'),
        (48, 'core cropwright render', 'library'),
        (24, 'core curation cropwright render', 'standard'),
        (48, 'core curation cropwright render', 'standard'),
    ],
)
def test_the_planned_memory_lines_equal_the_tables(card_gb: int, tiers: str, profile: str) -> None:
    mem = _mem_lines(printed_plan([(0, gb(card_gb), 0)], tiers, 'force=1'))
    frame_engine_gb = _table(f'_engine_need_gb {profile}')
    pe_gb = _table('pe_need_gb 224')
    region, pool, _budget, lanes, _workers = _table(
        f'_frame_engine_sizes_for_profile {profile}'
    ).split()
    assert mem['Engine models'] == f'{frame_engine_gb} GB on GPU 0 (profile {profile})'
    assert mem['PE encoders'] == f'{pe_gb} GB on each engine card'
    assert mem['Frame engine'] == (
        f'region {region} MiB, pool {pool} MiB, {lanes} decode lane(s) on GPU 0'
    )
    assert set(mem) == {'Engine models', 'PE encoders', 'Frame engine'}


def test_the_pe_line_appears_exactly_when_the_pe_group_is_installed() -> None:
    cards = [(0, gb(10), 0)]
    pe = _mem_lines(printed_plan(cards, 'core cropwright'))
    assert pe['Engine models'].startswith('8 GB on GPU 0')
    assert 'PE encoders' in pe
    mobile = _mem_lines(printed_plan(cards, 'core cropwright', 'encoder=mobileclip'))
    assert 'PE encoders' not in mobile
    with_curation = _mem_lines(printed_plan(cards, 'core curation', 'encoder=mobileclip'))
    assert 'PE encoders' in with_curation


def test_the_vlm_memory_line_appears_with_its_tier_from_the_catalog() -> None:
    cards = [(0, 49140, 0), (1, 49140, 0)]
    printed = printed_plan(cards, 'core curation vlm')
    vram = _table(f'source "{LIB}"; vlm_catalog_field gemma-4-e4b vram_gb')
    gpu = re.search(r'^  VLM_GPU_ID\s+(\d+)$', printed, re.MULTILINE)
    assert gpu, printed
    assert _mem_lines(printed)['VLM'] == f'about {vram} GB on GPU {gpu.group(1)} (gemma-4-e4b)'
    assert 'VLM' not in _mem_lines(printed_plan(cards, 'core cropwright'))


def test_the_off_line_says_nothing_only_with_every_tier_on() -> None:
    line = off_line([(0, 49140, 0), (1, 49140, 0)], 'core curation segmenter vlm trainer')
    assert line == '  OFF  nothing'


@pytest.mark.parametrize(
    ('gpus', 'profile'),
    [
        ([(0, gb(8), 0)], 'minimal'),
        ([(0, gb(10), 0)], 'minimal'),
        ([(0, gb(12), 0)], 'small'),
        ([(0, gb(16), 0)], 'standard'),
        ([(0, gb(24), 0)], 'standard'),
        ([(0, 49140, 0)], 'standard'),
        ([(0, gb(12), 0), (1, 49140, 0)], 'small'),
        ([(0, 49140, 0), (1, 49140, 0)], 'full'),
        ([(0, gb(24), 0), (1, gb(24), 0)], 'standard'),
        ([(0, 12288, 12288 - 11711)], 'small'),
    ],
)
def test_the_plan_for_every_card_shape_this_host_can_show(
    gpus: list[tuple[int, int, int]], profile: str
) -> None:
    rc, kv, _ = plan(gpus, '', 'force=1')
    assert rc == 0
    assert kv['GPU_PROFILE'] == profile
    assert 'ocr' not in off_line(gpus, '', 'force=1')


def test_a_dry_run_prints_the_off_line_and_mutates_nothing(shimmed: Shimmed) -> None:
    done = dry(shimmed, tiers='core,render')
    assert done.returncode == 0, done.stderr
    assert '  OFF  ' in done.stdout
    assert 'curation (tier off)' in done.stdout


def test_the_engine_follows_the_frame_engine_card_and_the_larger_card_hosts_frame_engine() -> None:
    rc, kv, _ = plan([(0, gb(24), 0), (1, 49140, 0)], 'core curation')
    assert rc == 0
    assert kv['FRAME_ENGINE_GPU_ID'] == kv['API_GPU_ID'] == '0'
    assert kv['OP_FRAME_ENGINE_INPUT_MIB'] == '64'


# --- a library-only install is sized by what it runs (library GPU memory plan, mechanism 1) -----------------

LIBRARY_TIERS = 'core cropwright render'
LIBRARY_SIZES = {
    'OP_FRAME_ENGINE_INPUT_MIB': '512',
    'OP_FRAME_ENGINE_POOL_MIB': '1536',
    'OP_FRAME_ENGINE_BUDGET_MIB': '1024',
    'OP_FRAME_ENGINE_LANES': '8',
    'OP_FRAME_ENGINE_WORKERS': '8',
}


@pytest.mark.parametrize('host', ['1x16', '1x24', '1x32', '1x40', '1x48', '2x24', '2x48'])
def test_a_library_only_install_on_a_big_card_gets_the_library_profile_and_its_sizes(
    host: str,
) -> None:
    rc, kv, _ = plan(HOSTS[host], LIBRARY_TIERS)
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'library'
    assert {key: kv[key] for key in LIBRARY_SIZES} == LIBRARY_SIZES


@pytest.mark.parametrize(
    ('host', 'profile'),
    [('1x24', 'standard'), ('1x48', 'standard'), ('2x24', 'standard'), ('2x48', 'full')],
)
def test_the_curation_tier_keeps_the_card_sized_profile(host: str, profile: str) -> None:
    rc, kv, _ = plan(HOSTS[host], 'core curation cropwright render')
    assert rc == 0
    assert kv['GPU_PROFILE'] == profile
    assert kv['OP_FRAME_ENGINE_INPUT_MIB'] != LIBRARY_SIZES['OP_FRAME_ENGINE_INPUT_MIB']


def test_a_card_below_the_standard_profile_keeps_its_own_profile() -> None:
    rc, kv, _ = plan(HOSTS['1x12'], LIBRARY_TIERS)
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'small'


def test_an_explicit_profile_wins_over_the_library_rule() -> None:
    rc, kv, _ = plan(HOSTS['1x48'], LIBRARY_TIERS, 'profile=full')
    assert rc == 0
    assert kv['GPU_PROFILE'] == 'full'
    assert kv['OP_FRAME_ENGINE_LANES'] == '16'


def test_the_library_models_need_what_the_gpu_plan_table_says() -> None:
    done = subprocess.run(
        ['bash', '-c', f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; _engine_need_gb library'],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.stdout.strip() == '5'


def test_pe_must_fit_beside_the_library_profile_models() -> None:
    """The engine's need is the library's own (5 GB), so a 16 GB card holds PE-Core beside it and no consent
    for MobileCLIP is asked where it is not needed."""
    rc, kv, _ = plan(HOSTS['1x16'], LIBRARY_TIERS)
    assert rc == 0
    assert kv['ENCODER_SETS'] == 'pe'
