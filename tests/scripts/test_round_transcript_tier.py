"""Tier ``transcript-real`` in the round: a release tier that asks for its inputs before anything starts, adds the video
tier and the OpenTranscribe connection to the fresh install with one installer run after every other tier of that
install, and never puts the token on a command line."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.release.test_acceptance_run import Fake
from tests.scripts.test_round_real import Round, rnd
from tests.scripts.test_round_sh import make_sandbox, plan_lines, run_round, tier_headers


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'test'))
import tiers


ROOT = Path(__file__).resolve().parents[2]
__all__ = ['rnd']  # the fixture, used by name
pytestmark = pytest.mark.timeout(900)

TIER = 'transcript-real'
TOKEN = 'ot-token-9f8e7d6c5b4a'
INPUTS = (
    'OP_R3_TRANSCRIBE_URL',
    'OP_R3_TRANSCRIBE_TOKEN_FILE',
    'OP_R3_ACCEPT_DEEPSTREAM_LICENCE',
    'OP_VIDEO_SET_V',
)
PREFLIGHT = ('--preflight', '--only', TIER)


def test_it_is_a_tier_of_the_release_set_that_needs_every_one_of_its_inputs():
    tier = {t.name: t for t in tiers.load()}[TIER]
    assert tier.in_full_round
    assert TIER in tiers.load_sets()['release-0.8.0']
    assert {f'input:{name}' for name in INPUTS} <= set(tier.needs)


def test_the_inputs_example_names_each_input():
    example = (ROOT / 'scripts/test/test_inputs.env.example').read_text().splitlines()
    assert {f'{name}=' for name in INPUTS} <= set(example)


def test_without_its_inputs_the_round_names_them_and_does_not_start(rnd: Round) -> None:
    done = rnd.run(*PREFLIGHT)
    assert done.returncode == 3, done.stdout + done.stderr
    for name in INPUTS:
        assert f'tier {TIER} needs input {name}' in done.stderr


def _inputs(rnd: Round, tmp_path: Path, url: str, **changed: str) -> None:
    token = tmp_path / 'ot.token'
    token.write_text(changed.pop('token', TOKEN))
    set_v = tmp_path / 'set_v'
    (set_v / 'derived' / 'speech').mkdir(parents=True)
    values = {
        'OP_R3_TRANSCRIBE_URL': url,
        'OP_R3_TRANSCRIBE_TOKEN_FILE': str(token),
        'OP_R3_ACCEPT_DEEPSTREAM_LICENCE': '1',
        'OP_VIDEO_SET_V': str(set_v),
        **changed,
    }
    rnd.inputs.write_text(''.join(f'{k}={v}\n' for k, v in values.items()))


def _refusals(done_stderr: str) -> list[str]:
    return [ln for ln in done_stderr.splitlines() if any(name in ln for name in INPUTS)]


@pytest.mark.parametrize(
    ('changed', 'says'),
    [
        ({}, None),
        ({'OP_R3_TRANSCRIBE_URL': 'http://127.0.0.1:9'}, 'does not answer'),
        ({'token': ''}, 'OP_R3_TRANSCRIBE_TOKEN_FILE'),
        ({'OP_R3_ACCEPT_DEEPSTREAM_LICENCE': '0'}, 'OP_R3_ACCEPT_DEEPSTREAM_LICENCE=1'),
        ({'OP_VIDEO_SET_V': '/nonexistent/set_v'}, 'OP_VIDEO_SET_V'),
    ],
    ids=['all-there', 'address-dead', 'token-file-empty', 'licence-not-accepted', 'no-clips'],
)
def test_the_preflight_asks_the_address_and_reads_the_token_file_at_the_start(
    rnd: Round, tmp_path: Path, changed: dict[str, str], says: str | None
) -> None:
    fake = Fake({('GET', '/health/ready'): (200, {'status': 'ok'})})
    try:
        _inputs(rnd, tmp_path, fake.url, **changed)
        done = rnd.run(*PREFLIGHT)
    finally:
        fake.srv.shutdown()
    if says is None:
        assert not _refusals(done.stderr), done.stderr
    else:
        assert done.returncode == 3, done.stdout + done.stderr
        assert any(says in ln for ln in _refusals(done.stderr)), done.stderr
    assert TOKEN not in done.stdout + done.stderr


def _plan(tmp_path: Path, licence: str, *args: str) -> tuple[str, Path]:
    root = make_sandbox(tmp_path / 'repo')
    token = tmp_path / 'ot.token'
    token.write_text(TOKEN)
    inputs = tmp_path / 'inputs.env'
    inputs.write_text(
        'OP_R3_TRANSCRIBE_URL=http://ot.example:5173\n'
        f'OP_R3_TRANSCRIBE_TOKEN_FILE={token}\n'
        f'OP_R3_ACCEPT_DEEPSTREAM_LICENCE={licence}\n'
    )
    done = run_round(root, '--dry-run', '--inputs', str(inputs), *args, check_returncode=True)
    return done.stdout, token


def _line(plan: str, step: str) -> str:
    return next(ln for ln in plan_lines(plan, TIER) if f'] {step}:' in ln).replace('\\', '')


def test_the_plan_runs_it_last_on_the_fresh_install_and_names_the_token_file_only(tmp_path):
    plan, token = _plan(tmp_path, '1')
    headers = tier_headers(plan)
    fresh = [t.name for t in tiers.load() if t.round == 'inst-fresh' and t.name in headers]
    assert {'py-install-cli', TIER} <= set(fresh)
    assert max(fresh, key=headers.index) == TIER
    steps = [ln.split()[1].rstrip(':') for ln in plan_lines(plan, TIER) if ': cd ' in ln]
    assert steps == ['clips', 'connect', 'health', 'library', 'check']
    connect = _line(plan, 'connect')
    assert '--tiers core,cropwright,render,curation,vlm,trainer,video ' in connect
    assert ' --accept-deepstream-licence ' in connect
    assert '--transcribe-url http://ot.example:5173 ' in connect
    assert f'--transcribe-token-file {token} ' in connect
    assert ',video=2 ' in connect
    assert f'--token-file {token} ' in _line(plan, 'check')
    assert TOKEN not in plan


def test_the_licence_is_accepted_only_where_the_input_says_so(tmp_path):
    plan, _ = _plan(tmp_path, '0', '--only', TIER)
    assert '--accept-deepstream-licence' not in _line(plan, 'connect')
