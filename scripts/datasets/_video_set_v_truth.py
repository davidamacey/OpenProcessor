"""Video set V: the judging sheets, the folded truth and the moment truth."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

from scripts.datasets._common import FetchError, sha256_file, write_json
from scripts.datasets._video_set_v_core import load_manifest, save_manifest
from scripts.datasets._video_set_v_ffmpeg import BASE, run_ffmpeg


if TYPE_CHECKING:
    import argparse
    from pathlib import Path


TRUTH_INTERVAL_S: Final = 2.0


TRUTH_FRAME_WIDTH: Final = 640


TRUTH_SOURCES: Final = frozenset({'commons', 'tos', 'sintel', 'netflix'})


TRUTH_SCHEMA: Final = 1


MIN_MOMENT_QUERIES: Final = 60


LABEL_VOCAB: Final = (
    'dog', 'cat', 'horse', 'bird', 'animal', 'child', 'baby', 'adult', 'crowd', 'beach', 'sea', 'pool', 'swimming',
    'concert', 'stage', 'music', 'instrument', 'festival', 'parade', 'fireworks', 'night', 'christmas', 'tree',
    'market', 'street', 'city', 'football', 'ball', 'sport', 'snow', 'ski', 'walking', 'running', 'indoor',
    'outdoor', 'car', 'water', 'sand', 'grass',
)  # fmt: skip


CATEGORY_QUERIES: Final[dict[str, tuple[tuple[str, tuple[str, ...]], ...]]] = {
    'Videos of children': (('children playing outdoors', ('child', 'outdoor')), ('a child running', ('child', 'running')), ('kids in a park', ('child', 'grass'))),
    'Videos of babies': (('a baby indoors', ('baby', 'indoor')), ('a baby with an adult', ('baby', 'adult')), ('a baby outdoors', ('baby', 'outdoor'))),
    'Videos of dogs': (('a dog running on a beach', ('dog', 'beach', 'running')), ('a dog on grass', ('dog', 'grass')), ('a dog and a child', ('dog', 'child'))),
    'Videos of cats': (('a cat indoors', ('cat', 'indoor')), ('a cat outdoors', ('cat', 'outdoor')), ('a cat and an adult', ('cat', 'adult'))),
    'Videos of horses': (('a horse in a field', ('horse', 'grass')), ('a person riding a horse', ('horse', 'adult')), ('a horse running', ('horse', 'running'))),
    'Videos of animals': (('birds on the water', ('bird', 'water')), ('an animal in the grass', ('animal', 'grass')), ('an animal at night', ('animal', 'night'))),
    'Videos of beaches': (('waves on a beach', ('beach', 'sea')), ('people on the sand', ('sand', 'adult')), ('a crowded beach', ('beach', 'crowd'))),
    'Videos of swimming': (('people swimming in a pool', ('swimming', 'pool')), ('swimming in the sea', ('swimming', 'sea')), ('a child in the water', ('child', 'water'))),
    'Videos of concerts': (('a concert on a stage', ('concert', 'stage')), ('a crowd at a concert', ('crowd', 'concert')), ('a band playing at night', ('music', 'night'))),
    'Videos of music': (('someone playing an instrument', ('instrument', 'adult')), ('music on a stage', ('music', 'stage')), ('a street musician', ('music', 'street'))),
    'Videos of festivals': (('a festival crowd', ('festival', 'crowd')), ('a festival at night', ('festival', 'night')), ('a street festival', ('festival', 'street'))),
    'Videos of parades': (('a parade in the street', ('parade', 'street')), ('a parade crowd', ('parade', 'crowd')), ('a marching band', ('parade', 'music'))),
    'Videos of fireworks': (('fireworks at night', ('fireworks', 'night')), ('fireworks over a city', ('fireworks', 'city')), ('fireworks and a crowd', ('fireworks', 'crowd'))),
    'Videos of Christmas': (('a christmas market', ('christmas', 'market')), ('christmas lights at night', ('christmas', 'night')), ('a christmas tree', ('christmas', 'tree'))),
    'Videos of association football': (('a football match', ('football', 'ball')), ('football players running', ('football', 'running')), ('a football crowd', ('football', 'crowd'))),
    'Videos of sports': (('people playing sport outdoors', ('sport', 'outdoor')), ('a ball game', ('sport', 'ball')), ('a crowd at a sport', ('sport', 'crowd'))),
    'Videos of skiing': (('skiing on snow', ('ski', 'snow')), ('a skier on a slope', ('ski', 'outdoor')), ('snow and people', ('snow', 'adult'))),
    'Videos of people': (('an adult talking indoors', ('adult', 'indoor')), ('people in the street', ('adult', 'street')), ('a group of people', ('crowd', 'adult'))),
    'Videos of people walking': (('people walking in a city', ('walking', 'city')), ('a person walking outdoors', ('walking', 'outdoor')), ('walking on the street', ('walking', 'street'))),
    'Videos of markets': (('a busy market', ('market', 'crowd')), ('people shopping at a market', ('market', 'adult')), ('a street market', ('market', 'street'))),
    'Videos of cities': (('a city street with cars', ('city', 'car')), ('a city at night', ('city', 'night')), ('people in a city', ('city', 'adult'))),
}  # fmt: skip


def build_moment_queries() -> list[dict[str, Any]]:
    """The moment queries, written from the clips' categories before any run reads them (card step 5)."""
    return [
        {'query_id': f'q{n:03d}', 'text': text, 'category': category, 'labels': list(labels)}
        for n, (category, text, labels) in enumerate(
            ((c, t, lb) for c, rows in CATEGORY_QUERIES.items() for t, lb in rows), start=1
        )
    ]


def frame_args(src: str, pattern: str) -> list[str]:
    """One JPEG every ``TRUTH_INTERVAL_S`` seconds by the ffmpeg CLI; frame ``n`` (from 1) is at ``(n - 1) * 2`` s."""
    vf = f'fps=1/{TRUTH_INTERVAL_S:g},scale={TRUTH_FRAME_WIDTH}:-2'
    return [*BASE, '-i', src, '-an', '-vf', vf, '-q:v', '4', pattern]


def truth_subjects(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The files that get judged: originals of the sources whose licence lets them carry truth."""
    return sorted(
        (
            e
            for e in files
            if e['kind'] == 'source' and e['source_id'] in TRUTH_SOURCES and e['truth_ok']
        ),
        key=lambda e: e['id'],
    )


def sheet_for(
    subject: dict[str, Any], frame_names: list[str], cast: list[str] | None = None
) -> dict[str, Any]:
    """The judging sheet of one clip: the frames in order with their times and the closed answer vocabulary."""
    return {
        'schema': TRUTH_SCHEMA, 'subject': subject['id'], 'source_id': subject['source_id'],
        'interval_s': TRUTH_INTERVAL_S, 'vocabulary': list(LABEL_VOCAB), 'cast': cast or [],
        'frames': [{'t_s': i * TRUTH_INTERVAL_S, 'file': n} for i, n in enumerate(frame_names)],
        'protocol': (
            'Per frame: labels (from the vocabulary only), people (labels A, B, ... for the same person across '
            'frames of this clip, or a cast name from cast.json when a film has one; never a name you cannot '
            'read from the picture), text (strings visible, as written). Two judges answer; the adjudicator '
            'settles the frames they disagree on; what is still open is left open.'
        ),
    }  # fmt: skip


def answer_errors(doc: dict[str, Any], sheet: dict[str, Any]) -> list[str]:
    """Problems of one judge's answer against its sheet (every frame once, vocabulary only)."""
    errors = []
    if doc.get('schema') != TRUTH_SCHEMA or doc.get('subject') != sheet['subject']:
        errors.append('schema or subject differs from the sheet')
    times = [f.get('t_s') for f in doc.get('frames', [])]
    if times != [f['t_s'] for f in sheet['frames']]:
        errors.append('the answer does not cover the sheet frames in order')
    for frame in doc.get('frames', []):
        extra = set(frame.get('labels', [])) - set(LABEL_VOCAB)
        if extra:
            errors.append(
                f'frame {frame.get("t_s")}: labels outside the vocabulary {sorted(extra)}'
            )
        if not all(isinstance(frame.get(k, []), list) for k in ('labels', 'people', 'text')):
            errors.append(f'frame {frame.get("t_s")}: labels, people and text must be lists')
    return errors


def _frame_key(frame: dict[str, Any]) -> tuple[frozenset[str], ...]:
    return tuple(frozenset(frame.get(k, [])) for k in ('labels', 'people', 'text'))


def fold_judges(
    first: dict[str, Any], second: dict[str, Any], adjudicated: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Per frame: ``confirmed`` when the two judges agree, ``adjudicated`` when the third reader settled it,
    otherwise ``open`` (kept, never used for a bar). The protocol of the chapter 7 judged truth."""
    third = {f['t_s']: f for f in (adjudicated or {}).get('frames', [])}
    out = []
    for a, b in zip(first['frames'], second['frames'], strict=True):
        frame, status = a, 'confirmed'
        if _frame_key(a) != _frame_key(b):
            frame, status = (third[a['t_s']], 'adjudicated') if a['t_s'] in third else (a, 'open')
        out.append({
            'status': status, 't_s': a['t_s'], 'labels': sorted(frame.get('labels', [])),
            'people': sorted(frame.get('people', [])), 'text': sorted(frame.get('text', [])),
        })  # fmt: skip
    return out


def spans_of(frames: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """``{value, start_s, end_s}`` runs of consecutive settled frames that hold ``value`` under ``key``."""
    runs: dict[str, list[list[float]]] = {}
    for frame in frames:
        if frame['status'] == 'open':
            continue
        for value in frame[key]:
            spans = runs.setdefault(value, [])
            if spans and frame['t_s'] - spans[-1][1] <= TRUTH_INTERVAL_S * 1.01:
                spans[-1][1] = frame['t_s']
            else:
                spans.append([frame['t_s'], frame['t_s']])
    return [
        {'value': v, 'start_s': s, 'end_s': e + TRUTH_INTERVAL_S}
        for v, spans in sorted(runs.items())
        for s, e in spans
    ]


def same_person_pairs(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pairs of frame times that show the same person label (the truth when no name can be given)."""
    seen: dict[str, float] = {}
    pairs: list[dict[str, Any]] = []
    for frame in frames:
        if frame['status'] == 'open':
            continue
        pairs += [
            {'person': label, 'a_s': seen[label], 'b_s': frame['t_s']}
            for label in frame['people']
            if label in seen
        ]
        seen.update(dict.fromkeys(frame['people'], frame['t_s']))
    return pairs


def truth_doc(subject: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'schema': TRUTH_SCHEMA, 'subject': subject, 'interval_s': TRUTH_INTERVAL_S, 'frames': frames,
        'open_frames': sum(1 for f in frames if f['status'] == 'open'),
        'label_spans': spans_of(frames, 'labels'), 'people_spans': spans_of(frames, 'people'),
        'text_spans': spans_of(frames, 'text'), 'same_person_pairs': same_person_pairs(frames),
    }  # fmt: skip


def truth_errors(doc: dict[str, Any]) -> list[str]:
    """The truth folder schema: one document per judged clip."""
    required = ('schema', 'subject', 'interval_s', 'frames', 'open_frames', 'label_spans', 'people_spans',
                'text_spans', 'same_person_pairs')  # fmt: skip
    errors = [f'truth lacks {k}' for k in required if k not in doc]
    errors += [
        f'frame {f.get("t_s")}: unknown status {f.get("status")!r}'
        for f in doc.get('frames', [])
        if f.get('status') not in {'confirmed', 'adjudicated', 'open'}
    ]
    spans = [*doc.get('label_spans', []), *doc.get('people_spans', []), *doc.get('text_spans', [])]
    errors += [
        f'span {s} is not a forward interval' for s in spans if not s['end_s'] > s['start_s'] >= 0
    ]
    return errors


def moment_truth(queries: list[dict[str, Any]], truths: list[dict[str, Any]]) -> dict[str, Any]:
    """Per query the spans of the clips whose settled frames hold every label of the query."""
    out = []
    for q in queries:
        spans = []
        for t in truths:
            hits = [
                {'status': f['status'], 't_s': f['t_s'], 'labels': ['hit']}
                for f in t['frames']
                if f['status'] != 'open' and set(q['labels']) <= set(f['labels'])
            ]
            spans += [
                {'subject': t['subject'], 'start_s': run['start_s'], 'end_s': run['end_s']}
                for run in spans_of(hits, 'labels')
            ]
        out.append(
            {'query_id': q['query_id'], 'text': q['text'], 'labels': q['labels'], 'spans': spans}
        )
    return {'schema': TRUTH_SCHEMA, 'queries': out}


def read_json(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return loaded


def cmd_truth_prepare(args: argparse.Namespace) -> int:
    """Frames every 2 s by the ffmpeg CLI and one judging sheet per clip; no picture is opened here."""
    doc = load_manifest(args.manifest)
    root: Path = args.data_root
    doc['moment_queries'] = build_moment_queries()
    for subject in truth_subjects(doc['files']):
        folder = root / 'truth' / 'frames' / subject['id']
        folder.mkdir(parents=True, exist_ok=True)
        if not any(folder.glob('*.jpg')):
            run_ffmpeg(
                args.ffmpeg, frame_args(str(root / subject['path']), str(folder / '%05d.jpg'))
            )
        cast_file = root / 'truth' / 'cast' / f'{subject["id"]}.json'
        cast = read_json(cast_file).get('cast', []) if cast_file.is_file() else None
        sheet = sheet_for(subject, sorted(p.name for p in folder.glob('*.jpg')), cast)
        write_json(root / 'truth' / 'sheets' / f'{subject["id"]}.json', sheet)
    save_manifest(args.manifest, doc)
    print(f'{len(doc["moment_queries"])} moment queries pinned in the manifest', flush=True)
    return 0


def cmd_truth_collect(args: argparse.Namespace) -> int:
    """Fold the judges' answers (two judges, an optional adjudicator) into the truth files and the moment spans."""
    doc = load_manifest(args.manifest)
    root: Path = args.data_root
    truths, unjudged, problems = [], 0, []
    for sheet_path in sorted((root / 'truth' / 'sheets').glob('*.json')):
        sheet = read_json(sheet_path)
        answers = root / 'truth' / 'answers'
        first, second, third = (
            answers / f'{sheet["subject"]}.{j}.json' for j in ('judge_a', 'judge_b', 'adjudicated')
        )
        if not (first.is_file() and second.is_file()):
            unjudged += 1
            continue
        a, b = read_json(first), read_json(second)
        c = read_json(third) if third.is_file() else None
        found = [
            f'{sheet["subject"]}: {e}'
            for d in (a, b, *([c] if c else []))
            for e in answer_errors(d, sheet)
        ]
        problems += found
        if not found:
            truths.append(truth_doc(sheet['subject'], fold_judges(a, b, c)))
    problems += [f'{t["subject"]}: {e}' for t in truths for e in truth_errors(t)]
    if problems:
        raise FetchError("the judges' answers are not valid: " + '; '.join(problems[:5]))
    files = {}
    for t in truths:
        path = root / 'truth' / f'{t["subject"]}.json'
        write_json(path, t)
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    moments = root / 'truth' / 'moment_truth.json'
    write_json(moments, moment_truth(doc.get('moment_queries') or build_moment_queries(), truths))
    files[moments.relative_to(root).as_posix()] = sha256_file(moments)
    doc['truth'] = {
        'judged': len(truths), 'unjudged': unjudged, 'open_frames': sum(t['open_frames'] for t in truths),
        'files': files,
    }  # fmt: skip
    save_manifest(args.manifest, doc)
    print(
        f'{len(truths)} clips judged, {unjudged} without both judges, {doc["truth"]["open_frames"]} open frames'
    )
    return 0
