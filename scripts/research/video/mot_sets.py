"""Truth sets of the tracker comparison in one shape (plan docs/design/v080_rust/14_tracker_reid_plan.md, section 6).

Research script, ships no product code. It reads each set's own annotation format and writes one converted layout
that ``tracker_compare.py`` scores::

    <out>/<sequence>/gt.txt         frame,id,left,top,width,height,1,<class name>   (1-based frames, pixels)
    <out>/<sequence>/ignore.txt     frame,left,top,width,height                     (frame 0 = every frame)
    <out>/<sequence>/seqinfo.json   {"name", "frames", "width", "height"}

Sets and what is read:

* UA-DETRAC: the per-sequence XML (``sequence/ignored_region/box``, ``frame/target_list/target`` with ``box`` and
  the ``vehicle_type`` attribute). Its ignored regions become ``ignore.txt`` rows of frame 0.
* CityFlow (AI City Challenge, track 1): one camera's ``gt/gt.txt`` in MOTChallenge columns, every row a vehicle.
* MOT17 (MOTChallenge 2D box, https://motchallenge.net/instructions/): ``gt/gt.txt`` columns
  ``frame,id,x,y,w,h,flag,class,visibility``; class 1 (pedestrian) with flag 1 is truth, the rows of the
  distractor classes (2, 7, 8, 12) become per-frame ignore boxes, as TrackEval's MOT17 handling treats them.

The licences of these sets forbid redistribution; nothing converted is committed.

Hypothesis files (the replay binary's and the device dumps') are MOTChallenge text
``frame,id,left,top,width,height,score,class``; ``read_hypothesis`` reads them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET  # nosec B405  the files are the dataset's own, read from the owner's disk
from dataclasses import dataclass
from pathlib import Path
from typing import Final


MOT17_PEDESTRIAN: Final = 1
MOT17_DISTRACTORS: Final = frozenset({2, 7, 8, 12})
ALL_FRAMES: Final = 0
_SEQUENCE_NAME: Final = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')


@dataclass(frozen=True, slots=True)
class Row:
    """One box of one frame; ``cls`` is a class name (``''`` when the file carries none)."""

    frame: int
    track: int
    left: float
    top: float
    width: float
    height: float
    cls: str = ''


@dataclass(frozen=True, slots=True)
class Region:
    """An ignore box; ``frame`` 0 means every frame of the sequence."""

    frame: int
    left: float
    top: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class Sequence:
    name: str
    frames: int
    width: int
    height: int
    truth: tuple[Row, ...]
    ignore: tuple[Region, ...]


def _check_name(name: str) -> str:
    if not _SEQUENCE_NAME.match(name):
        raise ValueError(f'sequence name {name!r} is not a plain file name')
    return name


def _num(text: str | None, what: str) -> float:
    if text is None:
        raise ValueError(f'missing {what}')
    return float(text)


def ua_detrac_sequence(xml_path: Path, *, width: int = 960, height: int = 540) -> Sequence:
    """One UA-DETRAC sequence (960 x 540 unless said otherwise) from its XML annotation."""
    root = ET.parse(xml_path).getroot()  # nosec B314  see the import
    name = _check_name(root.get('name') or xml_path.stem)
    ignore = tuple(
        Region(
            ALL_FRAMES,
            _num(b.get('left'), 'left'),
            _num(b.get('top'), 'top'),
            _num(b.get('width'), 'width'),
            _num(b.get('height'), 'height'),
        )
        for b in root.findall('./ignored_region/box')
    )
    rows: list[Row] = []
    frames = 0
    for frame in root.findall('./frame'):
        number = int(_num(frame.get('num'), 'frame num'))
        frames = max(frames, number)
        for target in frame.findall('./target_list/target'):
            box = target.find('box')
            attribute = target.find('attribute')
            if box is None or attribute is None:
                raise ValueError(
                    f'{xml_path.name} frame {number}: a target without box or attribute'
                )
            rows.append(
                Row(
                    number,
                    int(_num(target.get('id'), 'target id')),
                    _num(box.get('left'), 'left'),
                    _num(box.get('top'), 'top'),
                    _num(box.get('width'), 'width'),
                    _num(box.get('height'), 'height'),
                    attribute.get('vehicle_type') or '',
                ),
            )
    if frames == 0:
        raise ValueError(f'{xml_path.name} holds no frame')
    return Sequence(name, frames, width, height, tuple(rows), ignore)


def _columns(line: str, path: Path, number: int, minimum: int) -> list[str]:
    parts = [p.strip() for p in line.split(',')]
    if len(parts) < minimum:
        raise ValueError(
            f'{path.name} line {number}: {len(parts)} columns, need at least {minimum}'
        )
    return parts


def cityflow_camera(gt_path: Path, *, name: str, width: int, height: int) -> Sequence:
    """One CityFlow camera's ``gt/gt.txt`` (MOTChallenge columns; every row a vehicle)."""
    rows: list[Row] = []
    for number, line in enumerate(gt_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        c = _columns(line, gt_path, number, 6)
        rows.append(
            Row(int(c[0]), int(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5]), 'vehicle')
        )
    if not rows:
        raise ValueError(f'{gt_path} holds no row')
    return Sequence(_check_name(name), max(r.frame for r in rows), width, height, tuple(rows), ())


def mot17_sequence(gt_path: Path, *, name: str, frames: int, width: int, height: int) -> Sequence:
    """One MOT17 sequence's ``gt/gt.txt``: pedestrians are truth, distractor classes are per-frame ignore boxes."""
    rows: list[Row] = []
    ignore: list[Region] = []
    for number, line in enumerate(gt_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        c = _columns(line, gt_path, number, 8)
        frame, track = int(c[0]), int(c[1])
        box = (float(c[2]), float(c[3]), float(c[4]), float(c[5]))
        flag, cls = int(float(c[6])), int(float(c[7]))
        if cls in MOT17_DISTRACTORS:
            ignore.append(Region(frame, *box))
        elif cls == MOT17_PEDESTRIAN and flag == 1:
            rows.append(Row(frame, track, *box, 'pedestrian'))
    return Sequence(_check_name(name), frames, width, height, tuple(rows), tuple(ignore))


def read_hypothesis(path: Path) -> list[Row]:
    """MOTChallenge text ``frame,id,left,top,width,height,score,class``; a missing class column is ``''``."""
    rows: list[Row] = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        c = _columns(line, path, number, 6)
        cls = c[7] if len(c) > 7 and c[7] not in {'-1', ''} else ''
        rows.append(
            Row(int(c[0]), int(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5]), cls)
        )
    return rows


def write_sequence(seq: Sequence, out_dir: Path) -> Path:
    """Write the converted layout of one sequence under ``out_dir/<name>``."""
    target = out_dir / seq.name
    target.mkdir(parents=True, exist_ok=True)
    (target / 'gt.txt').write_text(
        ''.join(
            f'{r.frame},{r.track},{r.left},{r.top},{r.width},{r.height},1,{r.cls}\n'
            for r in seq.truth
        ),
    )
    (target / 'ignore.txt').write_text(
        ''.join(f'{g.frame},{g.left},{g.top},{g.width},{g.height}\n' for g in seq.ignore),
    )
    info = {'name': seq.name, 'frames': seq.frames, 'width': seq.width, 'height': seq.height}
    (target / 'seqinfo.json').write_text(json.dumps(info, sort_keys=True) + '\n')
    return target


def read_sequence(seq_dir: Path) -> Sequence:
    """Read back one converted sequence (the layout of the module docstring)."""
    info = json.loads((seq_dir / 'seqinfo.json').read_text())
    truth: list[Row] = []
    for number, line in enumerate((seq_dir / 'gt.txt').read_text().splitlines(), 1):
        if line.strip():
            c = _columns(line, seq_dir / 'gt.txt', number, 8)
            truth.append(
                Row(int(c[0]), int(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5]), c[7])
            )
    ignore: list[Region] = []
    for number, line in enumerate((seq_dir / 'ignore.txt').read_text().splitlines(), 1):
        if line.strip():
            c = _columns(line, seq_dir / 'ignore.txt', number, 5)
            ignore.append(Region(int(c[0]), float(c[1]), float(c[2]), float(c[3]), float(c[4])))
    return Sequence(
        info['name'], info['frames'], info['width'], info['height'], tuple(truth), tuple(ignore)
    )


def read_set(set_dir: Path) -> list[Sequence]:
    """Every converted sequence under ``set_dir``, sorted by name; an empty set is refused."""
    found = sorted(p.parent for p in set_dir.glob('*/seqinfo.json'))
    if not found:
        raise ValueError(f'{set_dir} holds no converted sequence')
    return [read_sequence(d) for d in found]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    sub = p.add_subparsers(dest='kind', required=True)
    d = sub.add_parser('ua-detrac', help='convert UA-DETRAC XML annotation files')
    d.add_argument('xml', nargs='+', type=Path)
    d.add_argument('--out', type=Path, required=True)
    c = sub.add_parser('cityflow', help='convert one CityFlow camera gt.txt')
    c.add_argument('gt', type=Path)
    c.add_argument('--name', required=True, help='sequence name, for example S01_c001')
    c.add_argument('--size', nargs=2, type=int, metavar=('W', 'H'), required=True)
    c.add_argument('--out', type=Path, required=True)
    m = sub.add_parser('mot17', help='convert one MOT17 sequence gt.txt')
    m.add_argument('gt', type=Path)
    m.add_argument('--name', required=True)
    m.add_argument('--frames', type=int, required=True, help='seqLength of its seqinfo.ini')
    m.add_argument('--size', nargs=2, type=int, metavar=('W', 'H'), required=True)
    m.add_argument('--out', type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.kind == 'ua-detrac':
        seqs = [ua_detrac_sequence(x) for x in a.xml]
    elif a.kind == 'cityflow':
        seqs = [cityflow_camera(a.gt, name=a.name, width=a.size[0], height=a.size[1])]
    else:
        seqs = [
            mot17_sequence(a.gt, name=a.name, frames=a.frames, width=a.size[0], height=a.size[1])
        ]
    for s in seqs:
        write_sequence(s, a.out)
    sys.stdout.write(f'{len(seqs)} sequence(s) written under {a.out}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
