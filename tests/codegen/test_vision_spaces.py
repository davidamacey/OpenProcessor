"""vision_spaces.py: the spaces and default models are read from the product, never typed."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import vision_spaces as gen


if TYPE_CHECKING:
    from pathlib import Path


COMMITTED: dict[str, Any] = json.loads(gen.OUT.read_text(encoding='utf-8'))


def test_the_committed_file_is_what_the_generator_renders() -> None:
    assert gen.main(['--check']) == 0


def test_one_changed_number_fails_the_check(tmp_path: Path) -> None:
    changed = json.loads(gen.OUT.read_text(encoding='utf-8'))
    changed['face_space']['dimension'] += 1
    stale = tmp_path / 'vision_spaces.json'
    stale.write_text(gen.render_json(changed), encoding='utf-8')
    assert gen.main(['--check', '--out', str(stale)]) == 1
    stale.write_text(gen.render_json(COMMITTED), encoding='utf-8')
    assert gen.main(['--check', '--out', str(stale)]) == 0


def test_a_model_setting_of_the_shell_never_reaches_the_file(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv('YOLO_MODEL', 'a_detector_of_this_shell')
    monkeypatch.setenv('PE_CROP_SIZE', '336')
    out = tmp_path / 'vision_spaces.json'
    assert gen.main(['--out', str(out)]) == 0
    assert out.read_text(encoding='utf-8') == gen.OUT.read_text(encoding='utf-8')


def test_every_space_is_listed_once_with_the_install_frame_space_first() -> None:
    names = [s['space'] for s in COMMITTED['image_spaces']]
    assert len(set(names)) == len(names) == 4
    assert names[0] == COMMITTED['default_frame_space']
    assert COMMITTED['default_crop_space'] in names
    for space in COMMITTED['image_spaces']:
        assert space['frame'] or space['crop']
        assert space['unit_length'] is True
        assert space['dimension'] > 0


def test_the_two_text_towers_differ_in_context_and_cleaning() -> None:
    towers = {s['encoder']: s['text'] for s in COMMITTED['image_spaces']}
    assert (towers['pe']['context_length'], towers['pe']['clean']) == (32, True)
    assert (towers['mobileclip']['context_length'], towers['mobileclip']['clean']) == (77, False)
    assert {t['pad_id'] for t in towers.values()} == {0}
