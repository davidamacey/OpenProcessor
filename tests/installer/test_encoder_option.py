"""`--encoder pe|mobileclip|both`: the library's image encoder is chosen at install time.

Lane P5 step 7 (chapter 6 card P5, owner ruling 26 Nov: "full use of the mobile clip and PE"). The
installer never picks MobileCLIP silently (its weights are under Apple's research licence): the option
is the consent, a typed word answers the question on a card where PE does not fit, and `--yes` or
`--unattended` is no consent. `both` builds both engine sets so a later switch is a re-embed with no
install; the encoder that serves is the one in `OP_CORE_ENCODER`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import REPO_ROOT, SCRIPT
from test_gpu_plan import _mem_lines, _table, gb, off_line, plan, printed_plan
from test_tty_prompts import ARGS as TTY_ARGS, run_with_tty


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

GROUPS = REPO_ROOT / 'scripts' / 'lib' / 'model_groups.sh'
MODEL_SETUP = REPO_ROOT / 'scripts' / 'lib' / 'model_setup.sh'
CLI = REPO_ROOT / 'scripts' / 'lib' / 'cli_core.sh'
LIBRARY = 'core cropwright render'
MOBILE_MODELS = {'mobileclip2_s2_image_encoder', 'mobileclip2_s2_text_encoder'}
PE_MODELS = {'pe_image_encoder', 'pe_crop_encoder', 'pe_text_encoder'}
LICENCE_URL = 'https://huggingface.co/apple/MobileCLIP2-S2'
SMALL_CARD = '0, NVIDIA RTX 3060, 8192, 0, 8.6\n'


def _groups(bash, tiers: str, encoder: str = '', both: bool = False) -> list[str]:
    env = (f'OP_CORE_ENCODER={encoder} ' if encoder else '') + (
        'MODEL_SETUP_BOTH_ENCODERS=1 ' if both else ''
    )
    done = bash(f'source "{GROUPS}"; {env}model_setup_groups_for_tiers "{tiers}"')
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


@pytest.mark.parametrize(
    ('tiers', 'encoder', 'both', 'pe', 'mobileclip'),
    [
        (LIBRARY, '', False, True, False),
        (LIBRARY, 'pe', False, True, False),
        (LIBRARY, 'mobileclip', False, False, True),
        (LIBRARY, 'pe', True, True, True),
        (LIBRARY, 'mobileclip', True, True, True),
        ('core curation', 'mobileclip', False, True, True),
        ('core curation', 'pe', False, True, False),
        ('curation', 'mobileclip', False, True, False),
    ],
)
def test_the_model_groups_for_each_tier_list_and_encoder(
    bash, tiers: str, encoder: str, both: bool, pe: bool, mobileclip: bool
) -> None:
    groups = _groups(bash, tiers, encoder, both)
    assert ('pe' in groups) is pe
    assert ('mobileclip' in groups) is mobileclip


def test_the_required_models_hold_the_groups_that_are_installed(bash) -> None:
    def required(encoder: str, both: bool) -> set[str]:
        env = f'OP_CORE_ENCODER={encoder} ' + ('MODEL_SETUP_BOTH_ENCODERS=1 ' if both else '')
        done = bash(f'source "{GROUPS}"; {env}model_setup_required_models "{LIBRARY}"')
        return set(done.stdout.strip().split(','))

    only_mobile = required('mobileclip', False)
    assert only_mobile >= MOBILE_MODELS
    assert not only_mobile & PE_MODELS
    both = required('mobileclip', True)
    assert both >= MOBILE_MODELS
    assert {'pe_image_encoder', 'pe_crop_encoder'} <= both


# ---- the CLI reads the installed encoder back ----------------------------------------------------


def _cli_groups(bash, tmp_path: Path, env_lines: str, state: str | None = None) -> list[str]:
    (tmp_path / '.env').write_text(env_lines)
    if state is not None:
        (tmp_path / '.install').mkdir()
        (tmp_path / '.install' / 'state.json').write_text(state)
    script = (
        f'source "{MODEL_SETUP}"; source "{CLI}"; PROJECT_DIR="{tmp_path}"; SCRIPT_DIR="{REPO_ROOT}/scripts"; '
        '_env_value() { awk -F= -v k="$1" \'$1 == k { print substr($0, length(k) + 2) }\' "$PROJECT_DIR/.env"; }; '
        'dc() { :; }; '
        'model_setup_run_groups() { model_setup_groups_for_tiers "$1" > "$PROJECT_DIR/groups.txt"; }; '
        'cmd_models_install ""'
    )
    done = bash(script)
    assert done.returncode == 0, done.stderr
    return (tmp_path / 'groups.txt').read_text().split()


def test_models_install_in_a_library_only_install_follows_the_encoder_in_env(
    bash, tmp_path: Path
) -> None:
    mobile = _cli_groups(bash, tmp_path, 'OP_CORE_ENCODER=mobileclip\n')
    assert 'mobileclip' in mobile
    assert 'pe' not in mobile


def test_models_install_without_an_encoder_in_env_is_pe(bash, tmp_path: Path) -> None:
    groups = _cli_groups(bash, tmp_path, 'OP_FACES_ENABLED=true\n')
    assert 'pe' in groups
    assert 'mobileclip' not in groups


def test_models_install_builds_both_when_the_install_recorded_both(bash, tmp_path: Path) -> None:
    state = json.dumps({'encoders': 'both'}, indent=2)
    groups = _cli_groups(bash, tmp_path, 'OP_CORE_ENCODER=pe\n', state)
    assert {'pe', 'mobileclip'} <= set(groups)


# ---- the plan --------------------------------------------------------------------------------


@pytest.mark.parametrize('card_gb', [12, 24, 48])
def test_a_card_that_holds_pe_picks_pe_with_no_question(card_gb: int) -> None:
    rc, kv, _ = plan([(0, gb(card_gb), 0)], 'core cropwright render')
    assert rc == 0
    assert (kv['ENCODER'], kv['ENCODER_SETS']) == ('pe', 'pe')


def test_a_card_that_cannot_hold_pe_asks_instead_of_picking() -> None:
    rc, kv, _ = plan([(0, gb(8), 0)], 'core cropwright render')
    assert rc == 0
    assert kv['ENCODER_SETS'] == 'ask'
    assert (kv['encoder_free_gb'], kv['encoder_need_gb']) == ('8', '10')


def test_force_accepts_pe_on_a_card_that_cannot_hold_it_with_a_warning() -> None:
    rc, kv, warns = plan([(0, gb(8), 0)], 'core cropwright render', 'force=1')
    assert rc == 0
    assert kv['ENCODER_SETS'] == 'pe'
    assert any('PE-Core' in w and 'forced' in w for w in warns)


def test_pe_asked_for_on_a_card_that_cannot_hold_it_is_refused_naming_mobileclip() -> None:
    rc, kv, _ = plan([(0, gb(8), 0)], 'core cropwright render', 'encoder=pe')
    assert rc == 1
    assert '--encoder mobileclip' in kv['refuse']


def test_mobileclip_fits_the_small_card_and_needs_no_pe() -> None:
    rc, kv, _ = plan([(0, gb(8), 0)], 'core cropwright render', 'encoder=mobileclip')
    assert rc == 0
    assert (kv['ENCODER'], kv['ENCODER_SETS']) == ('mobileclip', 'mobileclip')


def test_both_is_refused_where_the_two_sets_do_not_fit_and_served_by_pe_unless_told() -> None:
    rc, kv, _ = plan([(0, gb(12), 0)], 'core cropwright render', 'encoder=both')
    assert rc == 1
    assert 'both' in kv['refuse']
    rc, kv, _ = plan([(0, gb(24), 0)], 'core cropwright render', 'encoder=both')
    assert rc == 0
    assert (kv['ENCODER'], kv['ENCODER_SETS']) == ('pe', 'both')
    rc, kv, _ = plan(
        [(0, gb(24), 0)], 'core cropwright render', 'encoder=both', 'active=mobileclip'
    )
    assert (kv['ENCODER'], kv['ENCODER_SETS']) == ('mobileclip', 'both')


def test_the_curation_tier_keeps_pe_whatever_the_library_encoder() -> None:
    rc, kv, _ = plan([(0, gb(24), 0)], 'core curation', 'encoder=mobileclip')
    assert rc == 0
    assert kv['ENCODER_SETS'] == 'mobileclip'
    printed = printed_plan([(0, gb(24), 0)], 'core curation', 'encoder=mobileclip')
    assert {'PE encoders', 'MobileCLIP2-S2'} <= set(_mem_lines(printed))


# ---- the printed lines ------------------------------------------------------------------------


def _enc_line(printed: str) -> str:
    found = [ln for ln in printed.splitlines() if ln.startswith('  ENC  ')]
    assert len(found) == 1, printed
    return found[0]


@pytest.mark.parametrize('card_gb', [8, 12, 48])
def test_the_mobileclip_plan_counts_its_models_and_names_the_licence(card_gb: int) -> None:
    printed = printed_plan([(0, gb(card_gb), 0)], LIBRARY, 'encoder=mobileclip', 'force=1')
    mem = _mem_lines(printed)
    mobile_gb = _table('mobileclip_need_gb')
    assert mem['MobileCLIP2-S2'].startswith(f'{mobile_gb} GB')
    assert 'PE encoders' not in mem
    assert _enc_line(printed) == '  ENC  library encoder: MobileCLIP2-S2 (apple-amlr)'
    assert 'pe (library encoder mobileclip, curation off)' in off_line(
        [(0, gb(card_gb), 0)], LIBRARY, 'encoder=mobileclip', 'force=1'
    )


@pytest.mark.parametrize('card_gb', [12, 48])
def test_the_pe_plan_prints_the_pe_line_and_no_mobileclip_line(card_gb: int) -> None:
    printed = printed_plan([(0, gb(card_gb), 0)], LIBRARY)
    mem = _mem_lines(printed)
    assert 'PE encoders' in mem
    assert 'MobileCLIP2-S2' not in mem
    assert _enc_line(printed) == '  ENC  library encoder: PE-Core L/14-336 (Apache-2.0)'
    assert 'library encoder' not in off_line([(0, gb(card_gb), 0)], LIBRARY)


def test_the_both_plan_counts_both_and_names_the_serving_one() -> None:
    printed = printed_plan([(0, gb(48), 0)], LIBRARY, 'encoder=both')
    assert {'PE encoders', 'MobileCLIP2-S2'} <= set(_mem_lines(printed))
    assert 'PE-Core L/14-336 (Apache-2.0)' in _enc_line(printed)
    assert 'MobileCLIP2-S2 (apple-amlr)' in _enc_line(printed)


def test_the_printed_mobileclip_figure_is_not_below_the_measured_loadout() -> None:
    """docs-site/docs/deployment/gpu-sizing.mdx: image encoder about 1.7 GB, text encoder 0.7 GB,
    measured on a 48 GB card (an upper estimate: the image engine is FP16 since). Measurement M5 of
    card P5 replaces this floor with the resident figure."""
    assert int(_table('mobileclip_need_gb')) >= 1.7 + 0.7


# ---- the installer ----------------------------------------------------------------------------


def test_an_unknown_encoder_is_a_usage_error(shimmed: Shimmed) -> None:
    done = dry(shimmed, '--encoder', 'clip', tiers='core,cropwright,render')
    assert done.returncode == 2
    assert 'pe, mobileclip or both' in done.stderr


def test_the_option_names_itself_in_the_usage(shimmed: Shimmed) -> None:
    done = shimmed.run(['--help'])
    assert '--encoder pe|mobileclip|both' in done.stdout


def test_mobileclip_on_the_option_is_the_consent_and_is_written(shimmed: Shimmed) -> None:
    shimmed.gpus(SMALL_CARD)
    done = configure(shimmed, '--encoder', 'mobileclip', tiers='core,cropwright,render')
    assert done.returncode == 0, done.stderr[-1500:]
    env = env_file(shimmed)
    assert env['OP_CORE_ENCODER'] == 'mobileclip'
    required = set(env['OP_REQUIRED_MODELS'].split(','))
    assert required >= MOBILE_MODELS
    assert not required & PE_MODELS
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['encoders'] == 'mobileclip'
    assert 'library encoder: MobileCLIP2-S2 (apple-amlr)' in done.stdout + done.stderr


def test_pe_is_the_default_where_it_fits_and_is_written(shimmed: Shimmed) -> None:
    done = configure(shimmed, tiers='core,cropwright,render')
    assert done.returncode == 0, done.stderr[-1500:]
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'pe'
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['encoders'] == 'pe'


def test_both_builds_both_sets_and_serves_pe_unless_told(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--encoder', 'both', tiers='core,cropwright,render')
    assert done.returncode == 0, done.stderr[-1500:]
    env = env_file(shimmed)
    assert env['OP_CORE_ENCODER'] == 'pe'
    assert (MOBILE_MODELS | {'pe_image_encoder'}) <= set(env['OP_REQUIRED_MODELS'].split(','))
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['encoders'] == 'both'


def test_both_serves_the_encoder_already_chosen_in_the_environment(shimmed: Shimmed) -> None:
    done = configure(
        shimmed,
        '--encoder',
        'both',
        tiers='core,cropwright,render',
        OP_CORE_ENCODER='mobileclip',
    )
    assert done.returncode == 0, done.stderr[-1500:]
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'mobileclip'


def test_a_small_card_with_no_option_is_refused_unattended_with_the_words(
    shimmed: Shimmed,
) -> None:
    shimmed.gpus(SMALL_CARD)
    done = dry(shimmed, tiers='core,cropwright,render')
    assert done.returncode == 9
    text = done.stdout + done.stderr
    assert 'apple-amlr' in text
    assert LICENCE_URL in text
    assert 'PE-Core does not fit GPU 0 (8 GB free, needs 10 GB)' in text
    assert 'To use MobileCLIP2-S2 re-run with --encoder mobileclip' in text


def test_yes_is_no_consent_to_the_licence(shimmed: Shimmed) -> None:
    shimmed.gpus(SMALL_CARD)
    done = dry(shimmed, '--yes', tiers='core,cropwright,render')
    assert done.returncode == 9


def test_pe_asked_for_on_a_small_card_is_refused_naming_mobileclip(shimmed: Shimmed) -> None:
    shimmed.gpus(SMALL_CARD)
    done = dry(shimmed, '--encoder', 'pe', tiers='core,cropwright,render')
    assert done.returncode == 4
    assert '--encoder mobileclip' in done.stderr


def test_an_encoder_already_in_the_environment_counts_as_given(shimmed: Shimmed) -> None:
    shimmed.gpus(SMALL_CARD)
    done = dry(shimmed, tiers='core,cropwright,render', OP_CORE_ENCODER='mobileclip')
    assert done.returncode == 0, done.stderr[-1500:]


def test_the_typed_word_answers_the_question(shimmed: Shimmed) -> None:
    shimmed.gpus(SMALL_CARD)
    args = [a for a in TTY_ARGS if a not in ('--bind', '0.0.0.0')]
    rc, tty_out, err = run_with_tty(
        shimmed, args, 'accept', b"Type 'accept' to use MobileCLIP2-S2: "
    )
    assert rc == 0, err[-2000:]
    assert b"Type 'accept'" in tty_out
    assert 'apple-amlr' in err


def test_any_other_answer_refuses(shimmed: Shimmed) -> None:
    shimmed.gpus(SMALL_CARD)
    args = [a for a in TTY_ARGS if a not in ('--bind', '0.0.0.0')]
    rc, _, err = run_with_tty(shimmed, args, 'yes', b"Type 'accept' to use MobileCLIP2-S2: ")
    assert rc == 9
    assert 'license not accepted' in err


def test_a_rerun_keeps_the_encoder_and_the_other_option_says_each_library_needs_a_re_embed(
    shimmed: Shimmed,
) -> None:
    assert (
        configure(shimmed, '--encoder', 'mobileclip', tiers='core,cropwright,render').returncode
        == 0
    )
    again = configure(shimmed, tiers='core,cropwright,render')
    assert again.returncode == 0, again.stderr[-1500:]
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'mobileclip'
    other = configure(shimmed, '--encoder', 'pe', tiers='core,cropwright,render')
    assert other.returncode == 0, other.stderr[-1500:]
    text = other.stdout + other.stderr
    assert 're-embed' in text
    assert 'stay exported and load on demand' in text
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'pe'
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['encoders'] == 'both'


def test_the_script_documents_the_option_once() -> None:
    text = SCRIPT.read_text()
    assert text.count('--encoder pe|mobileclip|both') == 1


def test_both_with_serve_mobileclip_builds_both_and_serves_mobileclip(shimmed: Shimmed) -> None:
    done = configure(
        shimmed, '--encoder', 'both', '--serve', 'mobileclip', tiers='core,cropwright,render'
    )
    assert done.returncode == 0, done.stderr[-1500:]
    env = env_file(shimmed)
    assert env['OP_CORE_ENCODER'] == 'mobileclip'
    assert (MOBILE_MODELS | {'pe_image_encoder'}) <= set(env['OP_REQUIRED_MODELS'].split(','))
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['encoders'] == 'both'


def test_both_with_serve_pe_beats_the_encoder_in_the_environment(shimmed: Shimmed) -> None:
    done = configure(
        shimmed,
        '--encoder',
        'both',
        '--serve',
        'pe',
        tiers='core,cropwright,render',
        OP_CORE_ENCODER='mobileclip',
    )
    assert done.returncode == 0, done.stderr[-1500:]
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'pe'


@pytest.mark.parametrize(
    ('encoder', 'serve'), [('pe', 'mobileclip'), ('mobileclip', 'pe'), ('', 'pe')]
)
def test_serve_that_does_not_match_the_encoder_is_refused(
    shimmed: Shimmed, encoder: str, serve: str
) -> None:
    args = ['--serve', serve] + (['--encoder', encoder] if encoder else [])
    done = dry(shimmed, *args, tiers='core,cropwright,render')
    assert done.returncode == 2
    assert '--serve' in done.stderr


def test_an_unknown_serve_value_is_a_usage_error(shimmed: Shimmed) -> None:
    done = dry(shimmed, '--encoder', 'both', '--serve', 'both', tiers='core,cropwright,render')
    assert done.returncode == 2
    assert '--serve must be pe or mobileclip' in done.stderr


def test_serve_matching_a_single_encoder_is_accepted(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--encoder', 'pe', '--serve', 'pe', tiers='core,cropwright,render')
    assert done.returncode == 0, done.stderr[-1500:]
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'pe'


def test_changing_the_serving_encoder_with_serve_prints_the_re_embed_note(
    shimmed: Shimmed,
) -> None:
    first = configure(
        shimmed, '--encoder', 'both', '--serve', 'mobileclip', tiers='core,cropwright,render'
    )
    assert first.returncode == 0, first.stderr[-1500:]
    again = configure(shimmed, '--encoder', 'both', '--serve', 'pe', tiers='core,cropwright,render')
    assert again.returncode == 0, again.stderr[-1500:]
    assert 're-embed' in again.stdout + again.stderr
    assert env_file(shimmed)['OP_CORE_ENCODER'] == 'pe'


def test_the_serve_option_names_itself_in_the_usage(shimmed: Shimmed) -> None:
    done = shimmed.run(['--help'])
    assert '--serve pe|mobileclip' in done.stdout
