"""Plan 05 F0 and F7: contact sheets and the added-crop manifest of the video face review.

Research script, ships no product code. For two arms' dumps (the native engine and a reference arm, run RV6 format)
it writes, under one output folder that must be private (the clips are private, the reference arm is DeepStream's):

* one PNG sheet per category, each tile a crop of the judged frame with a caption:
  A. judged faces the native arm missed, by cause (``face_misses.py``);
  B. native face boxes on judged frames that match no judged crop (candidate real faces the truth lacks);
  C. the reference arm's face boxes that match no judged crop;
  D. judged faces the reference arm missed and the native arm found;
  E. judged faces both missed;
* ``index.html`` with the counts, the splits and the sheets;
* ``attribution.json``, the numbers;
* ``f7_added_crops.jsonl``, one row per candidate crop of B and C with a stable id, and the crops themselves under
  ``f7_crops/`` (``--crops``), for the two-judge round that scores only the added crops (plan 05 F7).

The frames are the judged frames the DV14c judges saw (``proposals.jsonl`` of the DV14c run names each frame file).
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.research.video import face_misses as fm, face_sheets as fs, trackers_eval as te


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Box = te.Box
JUDGE_INTERVAL_S: Final = 2.0
NATIVE_MARK: Final = (0, 200, 255)
REFERENCE_MARK: Final = (255, 60, 220)
TRUTH_MARK: Final = (60, 255, 80)
MANIFEST_NAME: Final = 'f7_added_crops.jsonl'


def frame_files(proposals: Path, frames_dir: Path) -> dict[tuple[str, float], Path]:
    """The judged frame file of each ``(clip, judged moment)``: the moment is the proposal's time snapped to 2 s."""
    out: dict[tuple[str, float], Path] = {}
    for line in proposals.read_text().splitlines():
        row = json.loads(line)
        t = round(round(row['pts'] / JUDGE_INTERVAL_S) * JUDGE_INTERVAL_S, 3)
        out[(row['clip'], t)] = frames_dir / row['frame']
    return out


@dataclass(frozen=True)
class Candidate:
    """A face box of an arm on a judged frame that matches no judged crop."""

    source: str
    clip: str
    t_s: float
    box: Box
    size_px: float
    score: float
    tracked: bool
    held: bool  # the reference arm's score of a box it carries without a detection (-0.1)
    w: int
    h: int
    id: str

    def row(self) -> dict[str, Any]:
        return {
            'id': self.id, 'source': self.source, 'category': 'B' if self.source == 'native' else 'C',
            'clip': self.clip, 't_s': self.t_s, 'box': list(self.box), 'size_px': round(self.size_px, 1),
            'score': self.score, 'tracked': self.tracked, 'held': self.held, 'frame_w': self.w, 'frame_h': self.h,
        }  # fmt: skip


def candidates(
    source: str,
    arm: fm.ArmDump,
    truth_by_clip: Mapping[str, Mapping[str, Any]],
    crops: Mapping[str, Mapping[float, Sequence[Box]]],
    *,
    min_px: float,
    match_iou: float,
) -> list[Candidate]:
    """Face boxes of at least ``min_px`` on the judged frames of an arm that overlap no judged crop at ``match_iou``."""
    out: list[Candidate] = []
    for clip in arm.frames:
        for jf in truth_by_clip[clip]['frames']:
            t_s = float(jf['t_s'])
            frame = arm.frame_at(clip, t_s)
            if frame is None:
                continue
            w, h = int(frame['w']), int(frame['h'])
            known = list(crops.get(clip, {}).get(t_s, ()))
            new = fm.unmatched_boxes(
                fm.frame_faces(frame), known, w, h, min_px=min_px, match_iou=match_iou
            )
            out.extend(
                Candidate(
                    source,
                    clip,
                    t_s,
                    fb.box,
                    fm.short_side_px(fb.box, w, h),
                    fb.score,
                    fb.track >= 0,
                    fb.score < 0,
                    w,
                    h,
                    fm.crop_id(source, clip, t_s, fb.box),
                )
                for fb in new
            )
    return out


def mark_duplicates(native: Sequence[Candidate], reference: Sequence[Candidate]) -> dict[str, str]:
    """The reference candidates that overlap a native candidate of the same moment at IoU 0.5: ``id -> native id``."""
    at: dict[tuple[str, float], list[Candidate]] = defaultdict(list)
    for c in native:
        at[(c.clip, c.t_s)].append(c)
    dup: dict[str, str] = {}
    for c in reference:
        for n in at.get((c.clip, c.t_s), ()):
            if te.iou(c.box, n.box) >= te.BARS['iou_min']:
                dup[c.id] = n.id
                break
    return dup


# ---------------------------------------------------------------------------------------------- tiles


class FaceLookup:
    """The face boxes of an arm at a judged moment (the nearest dumped frame), for the marks on a tile."""

    def __init__(self, arm: fm.ArmDump) -> None:
        self._arm = arm

    def at(self, clip: str, t_s: float) -> list[fm.FaceBox]:
        frame = self._arm.frame_at(clip, t_s)
        return fm.frame_faces(frame) if frame else []


def _marks(
    native: FaceLookup, reference: FaceLookup, clip: str, t_s: float, skip: Box | None
) -> tuple[fs.Mark, ...]:
    marks = [fs.Mark(f.box, NATIVE_MARK) for f in native.at(clip, t_s) if f.box != skip]
    marks += [fs.Mark(f.box, REFERENCE_MARK) for f in reference.at(clip, t_s) if f.box != skip]
    return tuple(marks)


def record_tile(
    r: fm.FaceRecord, files: Mapping[tuple[str, float], Path], marks: tuple[fs.Mark, ...], extra: str,
    scrfd_input: int,
) -> fs.Tile:  # fmt: skip
    inp = fm.input_px(r.size_px, r.w, r.h, scrfd_input)
    return fs.Tile(
        r.clip, r.t_s, r.box,
        [f'{r.clip} {r.t_s:.1f}s {r.identity}', f'{r.size_px:.0f}px in={inp:.0f}px {r.w}x{r.h}', extra],
        files.get((r.clip, round(r.t_s, 3))), marks,
    )  # fmt: skip


def candidate_tile(
    c: Candidate,
    files: Mapping[tuple[str, float], Path],
    marks: tuple[fs.Mark, ...],
    scrfd_input: int,
) -> fs.Tile:
    inp = fm.input_px(c.size_px, c.w, c.h, scrfd_input)
    kind = 'tracked' if c.tracked else 'untracked'
    return fs.Tile(
        c.clip, c.t_s, c.box,
        [f'{c.clip} {c.t_s:.1f}s {c.id}', f'{c.size_px:.0f}px in={inp:.0f}px s={c.score:.2f}', f'{c.source} {kind}'],
        files.get((c.clip, round(c.t_s, 3))), marks,
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- run


@dataclass(frozen=True)
class Sheet:
    name: str
    title: str
    total: int
    shown: int
    missing_frames: int


def _write(name: str, title: str, tiles: list[fs.Tile], out: Path, seed: int) -> Sheet:
    picked = fs.sample_tiles(tiles, fs.MAX_TILES, seed=seed)
    fs.write_sheet(picked, out / f'{name}.png', columns=8)
    return Sheet(name, title, len(tiles), len(picked), sum(t.frame is None for t in picked))


def _table(rows: Mapping[str, Mapping[str, int]]) -> str:
    body = ''.join(
        f'<tr><td>{html.escape(k)}</td><td>{v["faces"]}</td><td>{v["miss"]}</td>'
        f'<td>{v["miss"] / v["faces"]:.3f}</td></tr>'
        for k, v in rows.items()
    )
    return (
        f'<table><tr><th>bucket</th><th>faces</th><th>missed</th><th>rate</th></tr>{body}</table>'
    )


def write_index(out: Path, summary: Mapping[str, Any], sheets: Sequence[Sheet]) -> None:
    """``index.html``: the counts and the sheets (private: it shows private frames)."""
    head = (
        '<html><head><meta charset="utf-8"><title>video face review</title>'
        '<style>body{background:#181818;color:#ddd;font:14px sans-serif}td,th{padding:2px 8px}'
        'img{max-width:100%}</style></head><body><h1>Video face review (private)</h1>'
    )
    parts = [
        head,
        '<p>Tile boxes: yellow subject, cyan other native face boxes, magenta other reference-arm face boxes.</p>',
        f'<pre>{html.escape(json.dumps(summary["totals"], indent=1))}</pre>',
    ]
    for split, rows in summary['native']['by_split'].items():
        parts.append(f'<h3>native misses by {html.escape(split)}</h3>{_table(rows)}')
    parts += [
        f'<h2>{html.escape(s.title)} ({s.shown} of {s.total} shown)</h2><img src="{s.name}.png">'
        for s in sheets
    ]
    parts.append('</body></html>')
    (out / 'index.html').write_text('\n'.join(parts))


@dataclass(frozen=True)
class Inputs:
    native_dump: Path
    native_result: Path
    ref_dump: Path
    ref_result: Path
    identities: Path
    truth_dir: Path
    proposals: Path
    frames_dir: Path
    clock_correction: Path | None = None


@dataclass(frozen=True)
class Settings:
    min_px: float
    scrfd_input: int
    match_iou: float
    seed: int
    crops: bool


@dataclass(frozen=True)
class Context:
    """What every sheet builder shares: the frame files, both arms' boxes, the output folder and the settings."""

    out: Path
    files: Mapping[tuple[str, float], Path]
    native: FaceLookup
    ref: FaceLookup
    settings: Settings

    def sheet(self, name: str, title: str, tiles: list[fs.Tile]) -> Sheet | None:
        return _write(name, title, tiles, self.out, self.settings.seed) if tiles else None

    def record_tile(self, r: fm.FaceRecord, note: str) -> fs.Tile:
        marks = (fs.Mark(r.box, TRUTH_MARK), *_marks(self.native, self.ref, r.clip, r.t_s, r.box))
        return record_tile(r, self.files, marks, note, self.settings.scrfd_input)

    def candidate_tile(self, c: Candidate) -> fs.Tile:
        marks = _marks(self.native, self.ref, c.clip, c.t_s, c.box)
        return candidate_tile(c, self.files, marks, self.settings.scrfd_input)


def _key(r: fm.FaceRecord) -> tuple[str, float, str]:
    return (r.clip, r.t_s, r.identity)


def miss_sheets(
    ctx: Context, native: fm.ArmReport, ref: fm.ArmReport
) -> tuple[list[Sheet], dict[str, int]]:
    """Sheets A (native misses by cause), D (only the reference missed) and E (both missed), and their counts."""
    ref_by = {_key(r): r for r in ref.records}
    native_by = {_key(r): r for r in native.records}
    sheets: list[Sheet | None] = []
    for cause in fm.CAUSES:
        tiles = [
            ctx.record_tile(
                r, f'{cause} ref {"found" if ref_by[_key(r)].outcome == fm.HIT else "missed"}'
            )
            for r in native.misses
            if r.cause == cause
        ]
        sheets.append(ctx.sheet(f'A_{cause}', f'A. native missed, cause {cause}', tiles))
    only_ref = [r for r in ref.misses if native_by[_key(r)].outcome == fm.HIT]
    both = [r for r in native.misses if ref_by[_key(r)].outcome == fm.MISS]
    sheets.append(
        ctx.sheet(
            'D',
            'D. reference arm missed, native found',
            [ctx.record_tile(r, 'native hit') for r in only_ref],
        )
    )
    sheets.append(
        ctx.sheet('E', 'E. both arms missed', [ctx.record_tile(r, 'both missed') for r in both])
    )
    return [s for s in sheets if s], {
        'D_reference_missed_native_found': len(only_ref),
        'E_both_missed': len(both),
    }


def run(inp: Inputs, out: Path, settings: Settings) -> dict[str, Any]:
    """Build every sheet, the index, the numbers and the manifest under ``out``; return the numbers."""
    out.mkdir(parents=True, exist_ok=True)
    truth = te.read_truth(inp.identities, settings.min_px)
    clips, _ = te.read_result(inp.native_result)
    truth_by_clip = {
        c: json.loads((inp.truth_dir / f'{c}.json').read_text()) for c in clips.values()
    }
    correction = te.ClockCorrection.load(inp.clock_correction) if inp.clock_correction else None
    native_arm = fm.ArmDump.load(inp.native_dump, inp.native_result, correction)
    ref_arm = fm.ArmDump.load(inp.ref_dump, inp.ref_result, correction, arm_on_truth_clock=True)
    native, ref = (
        fm.attribute_arm(
            arm,
            truth_by_clip=truth_by_clip,
            identities=truth.identities,
            scrfd_input=settings.scrfd_input,
        )
        for arm in (native_arm, ref_arm)
    )
    ctx = Context(
        out,
        frame_files(inp.proposals, inp.frames_dir),
        FaceLookup(native_arm),
        FaceLookup(ref_arm),
        settings,
    )

    sheets, counts = miss_sheets(ctx, native, ref)
    judged_crops = fm.read_crop_boxes(inp.identities)
    ckw = {'min_px': settings.min_px, 'match_iou': settings.match_iou}
    nat_cands = candidates('native', native_arm, truth_by_clip, judged_crops, **ckw)
    ref_cands = candidates('deepstream', ref_arm, truth_by_clip, judged_crops, **ckw)
    dup = mark_duplicates(nat_cands, ref_cands)
    for name, title, cands in (
        ('B', 'B. native face boxes matching no judged crop', nat_cands),
        ('C', 'C. reference-arm face boxes matching no judged crop', ref_cands),
    ):
        sheet = ctx.sheet(name, title, [ctx.candidate_tile(c) for c in cands])
        if sheet:
            sheets.append(sheet)
    write_manifest(out, nat_cands, ref_cands, dup, ctx.files, crops=settings.crops)

    summary: dict[str, Any] = {
        'totals': {
            'native': native.totals, 'reference': ref.totals, 'clock_correction': str(inp.clock_correction) if inp.clock_correction else None,
            'native_candidates_B': len(nat_cands), 'reference_candidates_C': len(ref_cands),
            'reference_duplicates_of_native': len(dup), **counts,
            'sheets': {s.name: [s.shown, s.total, s.missing_frames] for s in sheets},
        },
        'native': native.as_json(),
        'reference': ref.as_json(),
        'candidates': candidate_counts(nat_cands, ref_cands),
        'min_face_px': settings.min_px,
        'match_iou': settings.match_iou,
    }  # fmt: skip
    (out / 'attribution.json').write_text(json.dumps(summary, indent=1))
    write_index(out, summary, sheets)
    return summary


def candidate_counts(native: Sequence[Candidate], ref: Sequence[Candidate]) -> dict[str, Any]:
    """Counts of the candidates by size band, tracked or not, for the report."""
    out: dict[str, Any] = {}
    for name, cands in (('native', native), ('reference', ref)):
        bands: dict[str, int] = defaultdict(int)
        for c in cands:
            bands[fm.frame_size_bucket(c.size_px)] += 1
        out[name] = {
            'total': len(cands), 'tracked': sum(c.tracked for c in cands),
            'held': sum(c.held for c in cands), 'by_size': dict(sorted(bands.items())),
            'clips': len({c.clip for c in cands}),
        }  # fmt: skip
    return out


def write_manifest(
    out: Path, native: Sequence[Candidate], ref: Sequence[Candidate], dup: Mapping[str, str],
    files: Mapping[tuple[str, float], Path], *, crops: bool,
) -> None:  # fmt: skip
    """``f7_added_crops.jsonl``: one row per candidate, with the crop file when ``crops`` is set."""
    rows = []
    for c in (*native, *ref):
        row = c.row()
        if c.id in dup:
            row['same_face_as'] = dup[c.id]
        frame = files.get((c.clip, round(c.t_s, 3)))
        if crops and frame is not None:
            name = f'f7_crops/{c.id}.jpg'
            fs.write_crop(frame, c.box, out / name)
            row['crop'] = name
        rows.append(json.dumps(row, sort_keys=True))
    (out / MANIFEST_NAME).write_text('\n'.join(rows) + '\n')


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in (
        'native-dump', 'native-result', 'ref-dump', 'ref-result', 'identities', 'truth-dir', 'proposals',
        'frames-dir', 'out',
    ):  # fmt: skip
        p.add_argument(f'--{name}', required=True)
    p.add_argument('--min-face-px', type=float, default=te.MIN_FACE_PX)
    p.add_argument('--scrfd-input', type=int, default=fm.SCRFD_INPUT)
    p.add_argument('--match-iou', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=14)
    p.add_argument(
        '--clock-correction',
        help='clock_correction.json: score on the container clock (the native arm as is, the reference arm moved back)',
    )
    p.add_argument(
        '--crops', action='store_true', help='write each candidate crop as a JPEG for the judges'
    )
    a = p.parse_args(argv)
    summary = run(
        Inputs(
            Path(a.native_dump), Path(a.native_result), Path(a.ref_dump), Path(a.ref_result),
            Path(a.identities), Path(a.truth_dir), Path(a.proposals), Path(a.frames_dir),
            Path(a.clock_correction) if a.clock_correction else None,
        ),
        Path(a.out),
        Settings(a.min_face_px, a.scrfd_input, a.match_iou, a.seed, a.crops),
    )  # fmt: skip
    sys.stdout.write(json.dumps(summary['totals'], indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
