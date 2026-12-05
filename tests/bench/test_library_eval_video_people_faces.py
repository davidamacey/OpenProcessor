"""library_eval_video, people row: an appearance is asked for only where a face was judged visible (c14-people).

The truth names people by what the judges saw in a frame: a back, a torso under an umbrella, a player a few
pixels tall. A face tracker can find none of those. RV6's bar (judged appearances found, at least 0.90) was
set on faces of at least 40 px the judges named (``docs/research/video_trackers.md``), so the people row
asks only for appearances with such a face in one of their frames (``people_faces.json`` of the truth folder),
and reports every judged appearance beside it as a diagnostic.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _video_eval_bars as ve_bars,
    _video_eval_rows_search as ve_rows_search,
    _video_set_v_input as vin,
)
from tests.bench import _video_eval_fakes as fx
from tests.bench.test_library_eval_video_copy_shapes import _set_v


if TYPE_CHECKING:
    from pathlib import Path

WHOLE = 'derived/phone_h264'


def _ctx(tmp_path: Path, rows: list[dict[str, Any]], tracks: list[tuple[float, float]]) -> Any:
    """cv_a's whole copy in the library with ``tracks`` (no person); ``rows`` are the judged appearances."""
    set_v = _set_v(tmp_path)
    gets = fx.library([fx.tile('ih')], {'ih': 'cv_a.mp4'})
    gets['/library/videos/ih'] = fx.detail('cv_a.mp4', folder=WHOLE)
    gets['/library/videos/ih/people'] = {'people': []}
    gets['/library/videos/ih/face_tracks'] = {
        'tracks': [
            {'track_no': n, 'person_id': None, 'start_s': s, 'end_s': e}
            for n, (s, e) in enumerate(tracks)
        ],
        'next_cursor': None,
    }
    gets['/library/people'] = {'people': [], 'next_cursor': None}
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)
    ctx.truth = fx.write_truth(tmp_path, 'people', rows)
    return ctx


def _row(start: float, end: float, label: str = 'A', **kw: Any) -> dict[str, Any]:
    return {
        'video': 'cv_a.ogv',
        'label': label,
        'start_s': start,
        'end_s': end,
        'live_action': True,
    } | kw


def _rows(ctx: Any) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in ve_rows_search.row_people(ctx)}


def test_a_person_with_no_judged_face_is_not_asked_of_the_tracker(tmp_path: Path) -> None:
    rows = [_row(4.0, 8.0), _row(20.0, 24.0, 'B', face=False)]
    got = _rows(_ctx(tmp_path, rows, [(4.0, 8.0)]))[ve_bars.PEOPLE_APPEARANCES.name]
    assert (got['k'], got['n'], got['verdict']) == (1, 1, 'pass')


def test_a_judged_face_the_tracker_missed_still_fails_the_bar(tmp_path: Path) -> None:
    rows = [_row(4.0, 8.0), _row(20.0, 24.0, 'B')]
    got = _rows(_ctx(tmp_path, rows, [(4.0, 8.0)]))[ve_bars.PEOPLE_APPEARANCES.name]
    assert (got['k'], got['n'], got['verdict']) == (1, 2, 'fail')


def test_every_judged_appearance_is_reported_beside_the_bar_and_never_judged(
    tmp_path: Path,
) -> None:
    rows = [_row(4.0, 8.0), _row(20.0, 24.0, 'B', face=False)]
    got = _rows(_ctx(tmp_path, rows, [(4.0, 8.0)]))[ve_bars.PEOPLE_ANY_PERSON_FOUND]
    assert (got['verdict'], got['k'], got['n']) == ('info', 1, 2)
    assert 'threshold' not in got


def test_without_the_faces_truth_the_bar_is_not_measured_and_says_why(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, [_row(4.0, 8.0)], [(4.0, 8.0)])
    (ctx.truth / 'people_faces.json').unlink()
    got = _rows(ctx)[ve_bars.PEOPLE_APPEARANCES.name]
    assert got['verdict'] == 'not_measured'
    assert 'people_faces.json' in got['note']


def test_the_faces_truth_names_judged_clips_by_their_file(tmp_path: Path) -> None:
    set_v = _set_v(tmp_path)
    folder = tmp_path / 'truth'
    folder.mkdir()
    (folder / 'people_faces.json').write_text(
        json.dumps(
            {
                'schema': 1,
                'min_face_px': 40.0,
                'faces': [
                    {'clip': 'cv_a', 't_s': 6.0, 'size_px': 52.0},
                    {'clip': 'film_not_judged', 't_s': 1.0, 'size_px': 90.0},
                ],
            }
        )
    )
    assert vin.truth_rows(folder, set_v, 'people_faces') == [{'video': 'cv_a.ogv', 't_s': 6.0}]


def test_a_face_under_the_judged_minimum_makes_no_appearance_eligible(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, [_row(4.0, 8.0)], [])
    doc = json.loads((ctx.truth / 'people_faces.json').read_text())
    for face in doc['faces']:
        face['size_px'] = 39.9
    (ctx.truth / 'people_faces.json').write_text(json.dumps(doc))
    assert _rows(ctx)[ve_bars.PEOPLE_APPEARANCES.name]['n'] == 0


def test_a_diagnostic_row_prints_its_counts_not_a_value_it_does_not_have(tmp_path: Path) -> None:
    from scripts.bench import library_eval_video as kit

    rows = [_row(4.0, 8.0), _row(20.0, 24.0, 'B', face=False)]
    shown = _rows(_ctx(tmp_path, rows, [(4.0, 8.0)]))[ve_bars.PEOPLE_ANY_PERSON_FOUND]
    assert kit.check_line(shown) == 'judged_persons_with_a_face_track: info (1 of 2)'
    assert kit.check_line(
        {'bar': 'x', 'verdict': 'pass', 'value': 1.0, 'op': '>=', 'threshold': 0.9}
    ) == ('x: pass (value 1.0, bar >= 0.9)')
