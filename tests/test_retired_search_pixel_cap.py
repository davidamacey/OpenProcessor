"""``OP_SEARCH_IMAGE_MAX_PIXELS`` is gone: the engine's own size limit answers the 413 of the
search by picture. A process or a ``.env`` that still sets it refuses to start instead of
ignoring it."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

import pytest

from src.config.curation import CurationConfig
from src.config.retired_env import RETIRED_ENV, reject_retired_env


NAME = 'OP_SEARCH_IMAGE_MAX_PIXELS'
ROOT = Path(__file__).resolve().parents[1]


def test_the_pixel_cap_is_retired_with_the_engines_limit_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert RETIRED_ENV[NAME].startswith('removed:')
    assert "engine's size limit answers the 413" in RETIRED_ENV[NAME]
    monkeypatch.setenv(NAME, '50000000')
    with pytest.raises(RuntimeError, match=NAME):
        reject_retired_env()


def test_the_curation_config_has_no_pixel_cap_field() -> None:
    assert 'search_image_max_pixels' not in {f.name for f in dataclasses.fields(CurationConfig)}


def test_the_installer_refuses_a_dotenv_that_sets_it(tmp_path: Path) -> None:
    env_file = tmp_path / '.env'
    env_file.write_text(f'{NAME}=50000000\n')
    script = f'source {ROOT / "scripts/lib/retired_env.sh"} && refuse_retired_env {env_file}'
    run = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, timeout=30, check=False
    )
    assert run.returncode == 2
    assert NAME in run.stderr
