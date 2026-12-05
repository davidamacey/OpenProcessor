"""library_eval_video: a copy that does not show the judged original's picture is not scored on it (c14-people).

A judged original's people are judged on its upright, whole picture. Two kinds of derived copy do not hold
that picture for the whole of the original's time: a speech copy loops the picture until the utterance
ends (it holds the original's time only up to the shorter of the two lengths), and a rot90 copy gets a
display matrix over unchanged pixels (every person is shown sideways, where no upright face detector
looks). The people rows score each copy only on what it shows.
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


if TYPE_CHECKING:
    from pathlib import Path


def _entries(original_s: float, speech_s: float) -> list[dict[str, Any]]:
    h264 = {'video_codec': 'h264', 'width': 1920, 'height': 1080, 'fps': 30.0}

    def derived(
        entry_id: str, path: str, parents: list[str], op: str, length: float
    ) -> dict[str, Any]:
        return fx.dv_entry(
            entry_id,
            path,
            'derived',
            facts=h264 | {'duration_s': length},
            derived_from=parents,
            derive={'op': op, 'args': ['-i', '$ROOT/x', '$ROOT/' + path]},
        )

    audio = fx.dv_entry('flac', 'librispeech/u.flac', 'audio', facts={'duration_s': speech_s})
    return [
        fx.dv_entry(
            'cv_a',
            'commons/cv_a.ogv',
            'source',
            facts={'video_codec': 'theora', 'width': 320, 'height': 240, 'duration_s': original_s},
        ),
        audio,
        derived('a_h264', 'derived/phone_h264/cv_a.mp4', ['cv_a'], 'phone_h264', original_s),
        derived('a_rot', 'derived/rot90/cv_a.mp4', ['a_h264'], 'rot90', original_s),
        derived('a_ls', 'derived/speech/cv_a__u.mp4', ['cv_a', 'flac'], 'speech', speech_s),
    ]


def _set_v(tmp_path: Path, original_s: float = 40.0, speech_s: float = 15.0) -> vin.SetV:
    path = tmp_path / 'video_set_v.json'
    path.write_text(
        json.dumps(
            {
                'schema': 1,
                'set': 'video_set_v',
                'tools': {},
                'files': _entries(original_s, speech_s),
            }
        )
    )
    return vin.load_set_v(path)


def _copy(set_v: vin.SetV, key: str) -> vin.Copy:
    return next(c for c in set_v.copies['cv_a.ogv'] if c.key == key)


def test_a_speech_copy_holds_the_original_only_as_far_as_the_shorter_of_the_two_lengths(
    tmp_path: Path,
) -> None:
    shorter = _copy(_set_v(tmp_path, original_s=40.0, speech_s=15.0), 'cv_a__u.mp4')
    assert (shorter.offset_s, shorter.end_s) == (0.0, 15.0)
    looped = _copy(_set_v(tmp_path, original_s=10.0, speech_s=15.0), 'cv_a__u.mp4')
    assert looped.end_s == 10.0  # the picture repeats after 10 s: nothing new of the original


def test_a_whole_copy_still_holds_every_time_of_the_original(tmp_path: Path) -> None:
    whole = _copy(_set_v(tmp_path), 'derived/phone_h264/cv_a.mp4')
    assert whole.end_s is None
    assert whole.upright


def test_only_a_rot90_copy_shows_the_people_sideways(tmp_path: Path) -> None:
    set_v = _set_v(tmp_path)
    assert not _copy(set_v, 'derived/rot90/cv_a.mp4').upright
    assert _copy(set_v, 'cv_a__u.mp4').upright


def _people_ctx(tmp_path: Path, tracks: dict[str, list[tuple[float, float]]]) -> Any:
    set_v = _set_v(tmp_path)
    folders = {'ih': 'derived/phone_h264', 'ir': 'derived/rot90', 'il': 'derived/speech'}
    names = {'ih': 'cv_a.mp4', 'ir': 'cv_a.mp4', 'il': 'cv_a__u.mp4'}
    gets = fx.library([fx.tile(i) for i in names], names)
    for i, name in names.items():
        gets[f'/library/videos/{i}'] = fx.detail(name, folder=folders[i])
        gets[f'/library/videos/{i}/people'] = {'people': []}
        gets[f'/library/videos/{i}/face_tracks'] = {
            'tracks': [
                {'track_no': n, 'person_id': None, 'start_s': s, 'end_s': e}
                for n, (s, e) in enumerate(tracks.get(i, []))
            ],
            'next_cursor': None,
        }
    gets['/library/people'] = {'people': [], 'next_cursor': None}
    ctx = fx.make_ctx(fx.FakeApi(gets), set_v, tmp_path)
    rows = [
        {'video': 'cv_a.ogv', 'label': 'A', 'start_s': 4.0, 'end_s': 8.0, 'live_action': True},
        {'video': 'cv_a.ogv', 'label': 'B', 'start_s': 20.0, 'end_s': 24.0, 'live_action': True},
    ]
    ctx.truth = fx.write_truth(tmp_path, 'people', rows)
    return ctx


def _appearances(ctx: Any) -> dict[str, Any]:
    return {r['bar']: r for r in ve_rows_search.row_people(ctx)}[ve_bars.PEOPLE_APPEARANCES.name]


def test_people_row_does_not_ask_a_sideways_copy_for_upright_faces(tmp_path: Path) -> None:
    ctx = _people_ctx(tmp_path, {'ih': [(4.0, 8.0), (20.0, 24.0)], 'il': [(4.0, 8.0)]})
    row = _appearances(ctx)
    # the whole copy holds both appearances, the speech copy the first (15 s), the rot90 copy none of them
    assert (row['k'], row['n']) == (3, 3)


def test_people_row_does_not_ask_a_speech_copy_for_time_it_does_not_hold(tmp_path: Path) -> None:
    ctx = _people_ctx(tmp_path, {'ih': [(4.0, 8.0), (20.0, 24.0)]})
    row = _appearances(ctx)
    assert (row['k'], row['n']) == (2, 3)  # the speech copy misses the 4-8 s appearance it holds
