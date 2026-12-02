"""The framing tool of the create-area evaluation kit (split from ``test_memories_eval.py`` by concern)."""

from __future__ import annotations

from typing import Any

from scripts.bench import library_eval_framing as fr


# ------------------------------------------------------------------ framing

FULL = {'from': [0.0, 0.0, 1.0, 1.0], 'to': [0.0, 0.0, 1.0, 1.0]}


def _shot(
    image_id: str, motion: dict[str, Any], chapter: str | None = None, transition: str = 'cut'
) -> dict[str, Any]:
    return {
        'image_id': image_id,
        'motion': motion,
        'chapter_title': chapter,
        'transition': transition,
    }


def _doc(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {'timeline': {'preset': 'landscape_1080p', 'items': items}}


def test_a_crop_through_a_face_is_a_cut_and_a_whole_photo_is_not() -> None:
    face = [[0.4, 0.4, 0.6, 0.6]]
    assert fr.shot_faces(face, FULL, 'landscape_1080p') == (1, 0)
    through = {'from': [0.5, 0.0, 1.0, 1.0], 'to': [0.5, 0.0, 1.0, 1.0]}
    assert fr.shot_faces(face, through, 'landscape_1080p') == (1, 1)
    away = {'from': [0.7, 0.0, 1.0, 1.0], 'to': [0.7, 0.0, 1.0, 1.0]}
    assert fr.shot_faces(face, away, 'landscape_1080p') == (1, 0)  # wholly outside is not shown


def test_a_pan_that_cuts_only_in_its_middle_frames_is_found() -> None:
    face = [[0.4, 0.4, 0.6, 0.6]]
    pan = {
        'from': [0.0, 0.0, 0.8, 1.0],
        'to': [0.2, 0.0, 1.0, 1.0],
    }  # holds the grown box at both ends
    assert (
        fr.shot_faces(
            face, {'from': [0.0, 0.0, 1.0, 1.0], 'to': [0.45, 0.0, 1.0, 1.0]}, 'landscape_1080p'
        )[1]
        == 1
    )
    assert fr.shot_faces(face, pan, 'landscape_1080p') == (1, 0)


def test_a_face_under_24_output_pixels_is_not_judged() -> None:
    tiny = [[0.5, 0.5, 0.502, 0.502]]
    through = {'from': [0.5, 0.0, 1.0, 1.0], 'to': [0.5, 0.0, 1.0, 1.0]}
    assert fr.shot_faces(tiny, through, 'landscape_1080p') == (0, 0)


def test_matched_cuts_need_centre_and_height_to_line_up() -> None:
    face = [[0.4, 0.3, 0.6, 0.5]]
    items = [_shot('a', FULL, 'c1'), _shot('b', FULL)]
    good = fr.measure([_doc(items)], {'a': face, 'b': face})
    assert (good['pairs'], good['aligned']) == (1, 1)
    moved = fr.measure([_doc(items)], {'a': face, 'b': [[0.1, 0.3, 0.3, 0.5]]})
    assert (moved['pairs'], moved['aligned']) == (1, 0)
    taller = fr.measure([_doc(items)], {'a': face, 'b': [[0.4, 0.3, 0.6, 0.65]]})
    assert taller['aligned'] == 0


def test_pairs_across_a_chapter_or_a_dissolve_or_a_photo_without_faces_are_not_judged() -> None:
    face = [[0.4, 0.3, 0.6, 0.5]]
    for second in (_shot('b', FULL, 'c2'), _shot('b', FULL, None, 'dissolve'), _shot('n', FULL)):
        c = fr.measure([_doc([_shot('a', FULL, 'c1'), second])], {'a': face, 'b': face})
        assert c['pairs'] == 0


class Timelines:
    def __init__(self, docs: list[dict[str, Any]], face: list[list[float]]) -> None:
        self.docs, self.face = docs, face

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/memories':
            return {
                'memories': [{'memory_id': str(i)} for i in range(len(self.docs))],
                'next_cursor': None,
            }
        if path.endswith('/timeline'):
            return self.docs[int(path.split('/')[-2])]
        return {'faces': [{'box': b} for b in self.face]}


def test_the_framing_bars_pass_a_clean_library_and_stop_on_too_few_memories() -> None:
    items = [_shot('a', FULL, 'c1')] + [_shot('a', FULL) for _ in range(6)]
    face = [[0.4, 0.3, 0.6, 0.5]]
    result, code = fr.score(Timelines([_doc(items)] * 40, face))
    assert [r['verdict'] for r in result['bars']] == ['pass', 'pass']
    assert code == 0
    assert fr.score(Timelines([_doc(items)] * 10, face))[1] == 3


def test_one_cut_face_in_forty_memories_fails_the_hard_zero() -> None:
    through = {'from': [0.5, 0.0, 1.0, 1.0], 'to': [0.5, 0.0, 1.0, 1.0]}
    docs = [_doc([_shot('a', FULL, 'c1')])] * 39 + [_doc([_shot('a', through, 'c1')])]
    result, code = fr.score(Timelines(docs, [[0.4, 0.4, 0.6, 0.6]]))
    assert code == 1
    assert result['bars'][0]['k'] == 1
