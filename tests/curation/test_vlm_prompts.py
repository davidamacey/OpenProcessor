"""Tests for :mod:`src.services.labeling.vlm_prompts`:
``PromptPack`` JSON round-trip and ``resolve_prompt_pack``'s
deployment-config resolution + fallback behavior.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK, PromptPack, resolve_prompt_pack


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_vlm_prompt_resolution_importable_before_vlm_prompts() -> None:
    """``vlm_prompt_resolution.py`` used to
    import ``PromptPack``/``BUILT_IN_PACKS`` from
    ``vlm_prompts.py`` at module level, while ``vlm_prompts.py`` itself
    imports this module back (for its re-export block) AFTER defining
    those names -- fine when ``vlm_prompts`` loads first (every existing
    caller's order), but importing ``vlm_prompt_resolution`` FIRST in a
    cold interpreter raised ``ImportError: cannot import name
    'active_prompt_pack' from partially initialized module`` because
    ``vlm_prompts``'s own import of this module hit it mid-initialization.
    Run in a subprocess so this genuinely starts from a cold
    ``sys.modules``, not whatever the test session already imported."""
    result = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import src.services.labeling.vlm_prompt_resolution as m; '
                'assert callable(m.active_prompt_pack)'
            ),
        ],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_to_dict_from_dict_round_trips() -> None:
    data = GENERIC_ITEM_PACK.to_dict()
    rebuilt = PromptPack.from_dict(data)
    assert rebuilt == GENERIC_ITEM_PACK


def test_from_dict_ignores_unknown_keys() -> None:
    """A pack file may carry a ``_comment`` field (this repo's convention
    for its other example config files) alongside the real pack data."""
    data = {'_comment': 'a worked example', **GENERIC_ITEM_PACK.to_dict()}
    rebuilt = PromptPack.from_dict(data)
    assert rebuilt == GENERIC_ITEM_PACK


def test_from_dict_missing_required_field_raises() -> None:
    data = GENERIC_ITEM_PACK.to_dict()
    del data['class_system']
    with pytest.raises(TypeError):
        PromptPack.from_dict(data)


def test_from_json_round_trips_to_dict(tmp_path: Path) -> None:
    path = tmp_path / 'pack.json'
    path.write_text(json.dumps(GENERIC_ITEM_PACK.to_dict()))
    loaded = PromptPack.from_json(path)
    assert loaded == GENERIC_ITEM_PACK
    # Real JSON -- not a repr dump.
    parsed = json.loads(path.read_text())
    assert parsed['name'] == 'generic_item_v1'


def test_from_json_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PromptPack.from_json(tmp_path / 'does_not_exist.json')


def test_example_pack_file_loads_and_differs_from_generic() -> None:
    """``data/prompt_pack.example.json`` (a worked, non-vehicle domain) must
    actually load and must not just be a renamed copy of the built-in
    generic pack."""
    from pathlib import Path as _Path

    example_path = _Path(__file__).resolve().parents[2] / 'data' / 'prompt_pack.example.json'
    pack = PromptPack.from_json(example_path)
    assert pack.name != GENERIC_ITEM_PACK.name
    assert pack.class_descriptions != GENERIC_ITEM_PACK.class_descriptions


@pytest.mark.parametrize('pack', [GENERIC_ITEM_PACK], ids=['generic_item_v1'])
def test_shipped_packs_ask_for_the_nested_region_boxes_shape(pack: PromptPack) -> None:
    """Every shipped
    combined prompt must ask for the list shape (``region_boxes:
    [{"box": ..., ...}]``), never the old flat
    ``region_bbox_correct``/``region_text``/``region_confidence`` top-
    level keys -- a flat-shape pack makes ``box_verdicts`` raise
    ``MultiRegionKeysMissingError`` on every combined call, silently
    capping every candidate to ``rejected``/``verifier_no_verdict``."""
    for prompt in (pack.combined_system, pack.combined_batch_system):
        assert 'region_boxes' in prompt
        assert '"box"' in prompt


def test_example_pack_file_asks_for_the_nested_region_boxes_shape() -> None:
    """Same check as above, for ``data/prompt_pack.example.json`` --
    the deployment-example file ``env.template`` points at, fixed
    alongside the built-in packs by the same M7 pass."""
    from pathlib import Path as _Path

    example_path = _Path(__file__).resolve().parents[2] / 'data' / 'prompt_pack.example.json'
    pack = PromptPack.from_json(example_path)
    for prompt in (pack.combined_system, pack.combined_batch_system):
        assert 'region_boxes' in prompt
        assert '"box"' in prompt
        assert 'region_bbox_correct' in prompt  # still asked for, just nested


def test_resolve_prompt_pack_is_the_built_in_generic_pack() -> None:
    """No pack is read from a file or the environment: the default is the built-in pack until a project
    activates a stored one (plan 25 card E9a)."""
    assert resolve_prompt_pack() is GENERIC_ITEM_PACK
