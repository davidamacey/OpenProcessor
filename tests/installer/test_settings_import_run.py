"""The upgrade carries the settings and secrets a 0.7.0 ``.env`` held into the app with no manual step (plan 25
card E4b): ``migrate_retired_env`` moves them out of ``.env`` (to ``.install/settings-import.env`` and to the
secret files), and the installer then runs ``python -m src.services.settings_import`` in a one-off ``db-migrate``
container after the migration and before the app services start, and deletes the file once it is imported.
"""

from __future__ import annotations

import os
import stat
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import dry
from installer_harness import install
from test_cli_project import cli

from src.services.settings_import.registry import registered


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

TOKEN = 'hf_v070TokenValue123'
MOVED = f'OP_SMTP_HOST=smtp.example.org\nOP_PASSWORD_SIGN_IN=false\nHF_TOKEN={TOKEN}\n'
NAMES = ('OP_SMTP_HOST', 'OP_PASSWORD_SIGN_IN', 'HF_TOKEN')


def _v070_install(shimmed: Shimmed, tiers: str = 'core', **env: str) -> Path:
    """A finished install whose ``.env`` then holds the three names 0.7.0 read from it (and, for a gated
    tier, no token file: 0.7.0 kept the token in ``.env``)."""
    first = install(shimmed, '--skip-models', tiers=tiers, **env)
    assert first.returncode == 0, first.stderr[-2000:]
    inst = shimmed.root / 'inst'
    (inst / 'secrets' / 'huggingface' / 'token').write_text('')
    (inst / '.env').write_text((inst / '.env').read_text() + MOVED)
    shimmed.log.write_text('')
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)
    return inst


def _keys(inst: Path) -> set[str]:
    return {
        line.split('=', 1)[0]
        for line in (inst / '.env').read_text().splitlines()
        if '=' in line and not line.startswith('#')
    }


def _import_calls(shimmed: Shimmed) -> list[str]:
    return [c for c in shimmed.mutating_docker_calls() if 'src.services.settings_import' in c]


def test_the_upgrade_imports_the_moved_values_before_the_services_start(shimmed: Shimmed) -> None:
    inst = _v070_install(shimmed)
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    assert not set(NAMES) & _keys(inst)
    token = inst / 'secrets' / 'huggingface' / 'token'
    assert token.read_text() == TOKEN
    assert stat.S_IMODE(token.stat().st_mode) == 0o600
    calls = shimmed.mutating_docker_calls()
    (imp,) = _import_calls(shimmed)
    assert calls.index(imp) < next(i for i, c in enumerate(calls) if ' up -d --remove-orphans' in c)
    assert ' run --rm ' in imp
    assert ' db-migrate ' in imp
    assert f'{inst}/.install/settings-import.env:/run/op-import/settings.env:ro' in imp
    assert imp.rstrip().endswith('/run/op-import/settings.env')
    assert 'scripts.db.migrate upgrade && python -m scripts.db.migrate check' in imp, (
        'the schema must be migrated'
    )
    assert 'settings_import --strict ' in imp, (
        'a name with no handler must keep the file, not drop it'
    )
    assert not (inst / '.install' / 'settings-import.env').exists()
    assert (inst / '.env.pre-0.8.0').is_file()


def test_no_value_reaches_an_argument_or_the_console(shimmed: Shimmed) -> None:
    _v070_install(shimmed)
    done = install(shimmed, '--yes')
    assert done.returncode == 0, done.stderr[-3000:]
    seen = shimmed.log.read_text() + done.stdout + done.stderr
    for value in (TOKEN, 'smtp.example.org'):
        assert value not in seen, f'{value} was passed or printed'


def test_the_importer_runs_as_the_owner_of_the_file_it_reads(shimmed: Shimmed) -> None:
    """The file is mode 600; a `db-migrate` container that runs as another user could not read it. The test runs
    as the file's owner itself (it cannot chown), so it pins the `--user` argument, not a different owner."""
    _v070_install(shimmed)
    assert install(shimmed, '--yes').returncode == 0
    (imp,) = _import_calls(shimmed)
    assert f' --user {os.getuid()}:{os.getgid()} ' in imp


def test_a_dry_run_plans_the_import_and_changes_nothing(shimmed: Shimmed) -> None:
    inst = _v070_install(shimmed)
    before = (inst / '.env').read_text()
    done = dry(shimmed)
    assert done.returncode == 0, done.stderr[-3000:]
    plan = [ln for ln in done.stdout.splitlines() if 'src.services.settings_import' in ln]
    assert len(plan) == 1, done.stdout[-3000:]
    assert plan[0].startswith('DRY: docker compose')
    assert f'{inst}/.install/settings-import.env:/run/op-import/settings.env:ro' in plan[0]
    assert (inst / '.env').read_text() == before
    assert not (inst / '.install' / 'settings-import.env').exists()
    assert (inst / 'secrets' / 'huggingface' / 'token').read_text() == ''


def test_a_failed_import_stops_the_upgrade_and_a_rerun_imports_again(shimmed: Shimmed) -> None:
    inst = _v070_install(shimmed)
    shimmed.flag('settings_import_fail')
    failed = install(shimmed, '--yes')
    assert failed.returncode != 0
    assert 'settings-import.env' in failed.stdout + failed.stderr
    assert 'OP_PASSWORD_SIGN_IN' in failed.stdout + failed.stderr
    assert not any(' up -d --remove-orphans' in c for c in shimmed.mutating_docker_calls())
    imp_file = inst / '.install' / 'settings-import.env'
    assert imp_file.is_file(), 'the values stay until they are imported'
    assert stat.S_IMODE(imp_file.stat().st_mode) == 0o600
    assert not set(NAMES) & _keys(inst)
    assert (inst / '.env.pre-0.8.0').is_file()
    (shimmed.state / 'settings_import_fail').unlink()
    again = install(shimmed, '--yes')
    assert again.returncode == 0, again.stderr[-3000:]
    assert not imp_file.exists()
    assert len(_import_calls(shimmed)) == 2


def test_an_env_with_nothing_moved_runs_no_import(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    assert install(shimmed, '--yes').returncode == 0
    assert not _import_calls(shimmed)


def test_start_after_a_no_start_upgrade_imports_before_it_starts(shimmed: Shimmed) -> None:
    """`--no-start` stops before anything of the new release runs; the `start` that finishes the upgrade is the
    one that migrates, so the import happens there."""
    inst = _v070_install(shimmed)
    held = install(shimmed, '--yes', '--no-start')
    assert held.returncode == 0, held.stderr[-3000:]
    assert (inst / '.install' / 'settings-import.env').is_file()
    assert not _import_calls(shimmed)
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 0, done.stdout + done.stderr
    calls = shimmed.mutating_docker_calls()
    (imp,) = _import_calls(shimmed)
    assert calls.index(imp) < next(i for i, c in enumerate(calls) if ' up -d --remove-orphans' in c)
    assert not (inst / '.install' / 'settings-import.env').exists()


def _segmenter_v070(shimmed: Shimmed) -> Path:
    token = shimmed.root / 'first_token'
    token.write_text('hf_firstInstallToken\n')
    token.chmod(0o600)
    return _v070_install(shimmed, tiers='segmenter', HF_TOKEN_FILE=str(token))


def test_a_segmenter_upgrade_reuses_the_token_moved_out_of_env(shimmed: Shimmed) -> None:
    """The gated tier asks for a token; the one 0.7.0 kept in `.env` is moved to its file first and is reused."""
    inst = _segmenter_v070(shimmed)
    done = install(shimmed, '--yes', '--skip-models', tiers='segmenter')
    assert done.returncode == 0, done.stderr[-3000:]
    assert (inst / 'secrets' / 'huggingface' / 'token').read_text() == TOKEN


def test_a_dry_run_of_a_segmenter_upgrade_counts_the_token_still_in_env(shimmed: Shimmed) -> None:
    """A dry run moves nothing, so the token is still a line of `.env`; it is a token the upgrade has."""
    inst = _segmenter_v070(shimmed)
    before = (inst / '.env').read_text()
    done = dry(shimmed, '--skip-models', tiers='segmenter')
    assert done.returncode == 0, done.stderr[-3000:]
    assert (inst / '.env').read_text() == before
    assert TOKEN not in done.stdout + done.stderr


def test_reset_hf_token_replaces_the_stored_file(shimmed: Shimmed) -> None:
    inst = _segmenter_v070(shimmed)
    fresh = shimmed.root / 'fresh_token'
    fresh.write_text('hf_freshReplacement\n')
    fresh.chmod(0o600)
    done = install(
        shimmed,
        '--yes',
        '--skip-models',
        '--reset-hf-token',
        tiers='segmenter',
        HF_TOKEN_FILE=str(fresh),
    )
    assert done.returncode == 0, done.stderr[-3000:]
    stored = inst / 'secrets' / 'huggingface' / 'token'
    assert stored.read_text() == 'hf_freshReplacement'
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600


def test_every_other_command_waits_for_the_pending_import(shimmed: Shimmed) -> None:
    """After a --no-start upgrade only `start` imports; a command that brings the app up would start it on
    defaults (password sign-in back on for an SSO-only install), so it is refused until `start` ran."""
    inst = _v070_install(shimmed)
    assert install(shimmed, '--yes', '--no-start').returncode == 0
    refused = cli(shimmed, inst, 'quarantine', 'on')
    assert refused.returncode != 0
    assert './openprocessor start' in refused.stdout + refused.stderr
    assert (inst / '.install' / 'settings-import.env').is_file()


# ---------------------------------------------------------------- the plate models on an upgrade

PLATE_FACT = 'OP_UPGRADE_PLATE_DETECTOR_SUPPLIED'


def _upgrade_from_070(shimmed: Shimmed, *supplied: str) -> Path:
    """An upgrade of a 0.7.0 install (it has no rewrite marker) that holds the ``supplied`` files, stopped before
    the start so the import file is still there to read."""
    inst = _v070_install(shimmed)
    (inst / '.install' / 'env-rewritten-0.8.0').unlink()
    for name in supplied:
        (inst / name).parent.mkdir(parents=True, exist_ok=True)
        (inst / name).write_bytes(b'weights')
    done = install(shimmed, '--yes', '--no-start')
    assert done.returncode == 0, done.stderr[-3000:]
    return inst


def _imported_names(inst: Path) -> list[str]:
    file = inst / '.install' / 'settings-import.env'
    return [line.split('=', 1)[0] for line in file.read_text().splitlines()]


@pytest.mark.parametrize(
    'supplied',
    [
        # 0.7.0 kept the detector under its old name in ./pytorch_models
        'pytorch_models/identity_text_detector/identity_text_detector.pt',
        'cache/pytorch_models/plate_detector/plate_detector.onnx',
        'models/identity_text_detector/1/model.onnx',
    ],
)
def test_an_upgrade_that_holds_a_plate_detector_keeps_the_plate_models_on(
    shimmed: Shimmed, supplied: str
) -> None:
    inst = _upgrade_from_070(shimmed, supplied)

    names = _imported_names(inst)
    assert names.count(PLATE_FACT) == 1
    assert PLATE_FACT in registered()


def test_an_upgrade_with_no_plate_detector_leaves_the_plate_models_off(shimmed: Shimmed) -> None:
    inst = _upgrade_from_070(shimmed)

    assert PLATE_FACT not in _imported_names(inst)


def test_a_rerun_of_the_installer_does_not_turn_the_plate_models_on(shimmed: Shimmed) -> None:
    first = install(shimmed, '--skip-models')
    assert first.returncode == 0, first.stderr[-2000:]
    supplied = shimmed.root / 'inst/cache/pytorch_models/plate_detector/plate_detector.pt'
    supplied.parent.mkdir(parents=True, exist_ok=True)
    supplied.write_bytes(b'weights')

    again = install(shimmed, '--yes', '--no-start')

    assert again.returncode == 0, again.stderr[-3000:]
    file = shimmed.root / 'inst/.install/settings-import.env'
    assert not file.exists()
