"""The face review (scripts/research/video/face_review.py) end to end on one synthetic clip."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from PIL import Image

from scripts.research.video import face_review as fr


if TYPE_CHECKING:
    from pathlib import Path

W, H = 1000, 500
KNOWN = (0.20, 0.20, 0.30, 0.40)
NEW = (0.60, 0.10, 0.70, 0.30)
OTHER = (0.80, 0.60, 0.90, 0.80)


def _face(box: tuple[float, float, float, float], track: int, score: float = 0.8) -> list[Any]:
    x1, y1, x2, y2 = box
    return [2, track, -1, 80, x1 * W, y1 * H, x2 * W, y2 * H, score]


def _arm(tmp_path: Path, name: str, frame_zero: list[list[Any]]) -> tuple[Path, Path]:
    rows = [
        {'s': 0, 'pts': i / 30, 'w': W, 'h': H, 'o': frame_zero if i == 0 else []} for i in range(4)
    ]
    dump = tmp_path / f'{name}.jsonl'
    dump.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    result = tmp_path / f'{name}_result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': '/x/cv_x.mp4'}) + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1}) + '\n'
    )  # fmt: skip
    return dump, result


def test_the_review_writes_sheets_manifest_crops_and_numbers(tmp_path: Path) -> None:
    native = _arm(tmp_path, 'native', [_face(KNOWN, 7), _face(NEW, -1)])
    ref = _arm(tmp_path, 'ref', [_face(KNOWN, 3), _face(OTHER, 4)])
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir()
    (truth_dir / 'cv_x.json').write_text(json.dumps({'frames': [{'t_s': 0.0, 'people': ['A']}]}))
    identities = tmp_path / 'truth.json'
    identities.write_text(
        json.dumps(
            {
                'schema': 2,
                'faces': [
                    {
                        'clip': 'cv_x',
                        't_s': 0.0,
                        'box': list(KNOWN),
                        'size_px': 100.0,
                        'label': 'P1',
                    },
                ],
            }
        )
    )
    frames_dir = tmp_path / 'frames'
    (frames_dir / 'cv_x').mkdir(parents=True)
    Image.new('RGB', (W, H), (80, 80, 80)).save(frames_dir / 'cv_x' / 't00000.000_frame.jpg')
    proposals = tmp_path / 'proposals.jsonl'
    proposals.write_text(
        json.dumps({'clip': 'cv_x', 'pts': 0.0, 'frame': 'cv_x/t00000.000_frame.jpg'}) + '\n'
    )
    out = tmp_path / 'review'

    summary = fr.run(
        fr.Inputs(
            native[0], native[1], ref[0], ref[1], identities, truth_dir, proposals, frames_dir
        ),
        out,
        fr.Settings(
            min_px=40.0, scrfd_input=640, match_iou=0.3, seed=14, crops=True, native_lag_frames=0
        ),
    )

    assert summary['totals']['native'] == {'faces': 1, 'hit': 1, 'miss': 0}
    assert summary['totals']['native_candidates_B'] == 1
    assert summary['totals']['reference_candidates_C'] == 1
    rows = [json.loads(x) for x in (out / fr.MANIFEST_NAME).read_text().splitlines()]
    assert sorted(r['category'] for r in rows) == ['B', 'C']
    assert all((out / r['crop']).is_file() for r in rows)
    assert len({r['id'] for r in rows}) == 2
    assert (out / 'B.png').is_file()
    assert (out / 'C.png').is_file()
    assert (out / 'index.html').read_text().startswith('<html>')
    assert not (out / 'A_detector_miss.png').exists()


def test_a_reference_candidate_on_a_native_candidate_is_marked_the_same_face() -> None:
    def cand(source: str, box: tuple[float, float, float, float]) -> fr.Candidate:
        return fr.Candidate(
            source, 'c', 0.0, box, 100.0, 0.8, True, False, W, H, f'{source}-{box[0]}'
        )

    native = [cand('native', NEW)]
    reference = [cand('deepstream', NEW), cand('deepstream', OTHER)]
    assert fr.mark_duplicates(native, reference) == {f'deepstream-{NEW[0]}': f'native-{NEW[0]}'}
