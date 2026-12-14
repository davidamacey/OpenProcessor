"""Offline tests of the copy-text research harness (no GPU, no Paddle)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parents[2] / 'scripts' / 'research' / 'copy_text_ocr'
sys.path.insert(0, str(HERE))

merge = importlib.import_module('merge')
score = importlib.import_module('score')


W, H = 1000, 1000


def rect(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def line(text: str, poly: list[list[float]]) -> dict[str, Any]:
    served = score.served_line(text, poly, W, H, 0.9)
    assert served is not None
    return dict(served)


def test_served_line_matches_text_line_wire_clamp() -> None:
    got = score.served_line('ab', [[-50, 10], [100, 10], [100, 60], [-50, 60]], W, H)
    assert got is not None
    assert got['box'] == [0.0, 0.01, 0.1, 0.06]


def test_served_line_drops_no_area_and_blank_text() -> None:
    assert score.served_line('ab', rect(1100, 10, 1200, 60), W, H) is None
    assert score.served_line('  ', rect(10, 10, 100, 60), W, H) is None


def test_kit_rule_is_the_kits_own() -> None:
    words = [
        {'text': 'HELLO', 'box': [0.1, 0.1, 0.2, 0.15]},
        {'text': 'WORLD', 'box': [0.22, 0.1, 0.32, 0.15]},
    ]
    (labelled,) = score.group_lines(words)
    assert labelled['text'] == 'HELLO WORLD'
    assert score.found(labelled, [line('hello, world', rect(100, 100, 320, 150))])
    assert not score.found(labelled, [line('hello', rect(100, 100, 200, 150))])


def test_merge_joins_two_boxes_on_one_line() -> None:
    a = line('HELLO', rect(100, 100, 200, 150))
    b = line('WORLD', rect(220, 100, 320, 150))
    (joined,) = merge.merge_lines([b, a], 0.5, W, H)
    assert joined['text'] == 'HELLO WORLD'
    assert joined['box'] == pytest.approx([0.1, 0.1, 0.32, 0.15])


def test_merge_keeps_two_columns_apart() -> None:
    left = line('LEFT', rect(100, 100, 200, 150))
    right = line('RIGHT', rect(500, 100, 600, 150))
    assert len(merge.merge_lines([left, right], 1.5, W, H)) == 2


def test_merge_keeps_stacked_lines_apart() -> None:
    top = line('TOP', rect(100, 100, 200, 150))
    below = line('BELOW', rect(100, 160, 200, 210))
    assert len(merge.merge_lines([top, below], 1.5, W, H)) == 2


def test_merge_gap_over_k_splits() -> None:
    a = line('AA', rect(100, 100, 200, 150))
    b = line('BB', rect(300, 100, 400, 150))  # 100 px gap = 2 heights
    assert len(merge.merge_lines([a, b], 1.5, W, H)) == 2
    assert len(merge.merge_lines([a, b], 2.5, W, H)) == 1


def test_merge_height_ratio_blocks() -> None:
    small = line('SMALL', rect(100, 100, 200, 130))
    big = line('BIG', rect(210, 100, 400, 200))
    assert len(merge.merge_lines([small, big], 1.0, W, H)) == 2


def test_merge_rotated_line_joins() -> None:
    import math

    def tilted(x: float, y: float, w: float, h: float, deg: float) -> list[list[float]]:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        pts = [(0, 0), (w, 0), (w, h), (0, h)]
        return [[x + px * c - py * s, y + px * s + py * c] for px, py in pts]

    a = line('ONE', tilted(100, 300, 100, 40, 30))
    b = line(
        'TWO',
        tilted(
            100 + 120 * math.cos(math.radians(30)),
            300 + 120 * math.sin(math.radians(30)),
            100,
            40,
            30,
        ),
    )
    (joined,) = merge.merge_lines([a, b], 0.5, W, H)
    assert joined['text'] == 'ONE TWO'


def test_merge_score_is_character_weighted() -> None:
    a = line('AAAA', rect(100, 100, 200, 150))
    a['score'] = 1.0
    b = line('BB', rect(210, 100, 300, 150))
    b['score'] = 0.4
    (joined,) = merge.merge_lines([a, b], 0.5, W, H)
    assert joined['score'] == pytest.approx((4 * 1.0 + 2 * 0.4) / 6)


def test_over_merge_detects_two_rows_in_one_served_line() -> None:
    words = [
        {'text': 'ALPHA', 'box': [0.1, 0.1, 0.2, 0.15]},
        {'text': 'OMEGA', 'box': [0.7, 0.5, 0.8, 0.55]},
    ]
    labelled = score.group_lines(words)
    glued = line('ALPHA OMEGA', rect(100, 100, 800, 550))
    assert score.is_over_merged(glued, labelled, W, H)
    ok = line('ALPHA', rect(100, 100, 200, 150))
    assert not score.is_over_merged(ok, labelled, W, H)


def test_bootstrap_diff_interval_brackets_point() -> None:
    arm = {f'p{i}': {'f': 1, 't': 2} for i in range(20)}
    base = {f'p{i}': {'f': 0, 't': 2} for i in range(20)}
    got = score.bootstrap_diff(arm, base, 'f', 't')
    assert got['diff'] == pytest.approx(0.5)
    assert got['lo'] <= got['diff'] <= got['hi']
