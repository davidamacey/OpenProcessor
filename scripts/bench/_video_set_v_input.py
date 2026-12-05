"""The video kit's inputs: set V's manifest and judged truth as DV14 writes them (``scripts/datasets/video_set_v.py``).

One format. The manifest is read with DV14's own loader and checked with its ``validate_manifest``; the
truth folder is the ``truth/`` folder of the data root (``<subject>.json`` per judged clip and
``moment_truth.json``), checked with DV14's ``truth_errors``. The kit's rows are derived here and nowhere else:

* a ``source``, or a ``derived`` file that is a library video, is a ``clip``; ``video_crafted`` is ``crafted_bad`` with
  its ``expected_refusal``; ``motion`` is ``motion_good``; ``live_still`` with ``stem_collision`` is
  ``live_collision``; a motion or Live intermediate (``derive.op`` ``motion_clip``, ``live_clip``) is no library file;
* a ``source`` or ``derived`` file is a library ``clip`` only in a container the product accepts (the ISO base
  media family, ``ISO_CONTAINERS``: INTERFACE fact 2). Set V holds the Commons originals (``.ogv``, ``.webm``) and the
  films' ``.mkv`` as sources to derive from and to judge; the product never registers them, so the ingest row expects
  their derived MP4 and MOV copies and not them;
* a file name that set V holds in more than one folder (``tos_00.mp4`` under four) is named by its path from the data
  root (:attr:`VideoFile.name`); the library item is found by the folder the video detail serves
  (:meth:`SetV.key_of`);
* the truth names the judged originals (``cv_1003102.ogv``) and the library holds only their derived copies, so
  :attr:`SetV.copies` maps each judged original to the library clips derived from it (:class:`Copy`: the clip's key, where
  its time zero sits on the original's timeline, and the end of the cut when the copy is a part of the original). A derived file
  names its source in ``derived_from`` (a list of manifest ids; a derived file of a derived file is followed to the root,
  audio parents are no source) and its seek in ``derive.args`` (``-ss``); a judged original that is itself a library clip is
  its own copy. A judged original with no copy is listed by :meth:`SetV.without_copy`: its rows are not measurable;
* ``codec_class`` is read from the probed ``facts`` (:func:`codec_class_of`); ``container`` is the file suffix;
* the captions of a ``mov_text`` clip are its own ``captions`` cues, those of a sidecar clip the cues of its
  ``<id>_cues`` entry;
* a people span may carry ``stills`` (the file names of that person's stills, for the join bar); DV14's judge does not
  write them yet, so the join row is too small to score until it does;
* the truth rows are ``frames`` (the JPEG every 2 s), ``moments`` (``moment_truth.json``), ``text`` (the judged
  text spans and the strings planted by ``text_h264``) and ``people`` (the judged people spans).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.bench._eval_api import refuse
from scripts.datasets._video_set_v_core import load_manifest, validate_manifest
from scripts.datasets._video_set_v_truth import (
    TRUTH_INTERVAL_S,
    read_json,
    truth_errors,
    truth_subjects,
)


Cue = tuple[float, float, str]  # start_s, end_s, text
FRAMES_FOLDER = 'frames'
LIVE_ACTION_SOURCES = frozenset(
    {'commons', 'netflix'}
)  # the judged sources that are not animated films
INTERMEDIATE_OPS = frozenset(
    {'motion_clip', 'live_clip'}
)  # clips cut only to be packed into a motion or Live photo
SIDECAR_SOURCES = frozenset({'srt', 'vtt'})
LOOPED_OPS = frozenset(
    {'speech'}
)  # the picture loops until the sound ends: the copy holds the original's time only as far as both reach
SIDEWAYS_OPS = frozenset(
    {'rot90'}
)  # a display matrix over unchanged pixels: every person is shown sideways
UHD_WIDTH = 3840
ISO_CONTAINERS = frozenset(
    {'mp4', 'm4v', 'mov', '3gp'}
)  # the only videos the product registers (INTERFACE fact 2)


@dataclass(frozen=True)
class VideoFile:
    """One library file of the manifest, in the keys the rows read."""

    id: str
    file: str
    kind: str  # clip, crafted_bad, live_still, live_collision, motion_crafted, motion_good
    codec_class: str
    duration_s: float
    refusal_code: str | None = (
        None  # crafted_bad, motion_crafted: the code the file is refused with
    )
    live_clip: str | None = None  # live_still: the file name of its clip
    container: str = 'mp4'
    audio_codec: str | None = (
        None  # ffprobe's name of the sound (``aac``, ``pcm_s16le``); ``None`` is silent
    )
    derive_op: str = ''  # the derive builder of a derived file (``speech``, ``phone_h264``, ...)
    fps: float = 30.0
    caption_truth: tuple[
        tuple[str, tuple[Cue, ...]], ...
    ] = ()  # (source, cues) of each caption source
    key: str = ''  # the file's path when set V holds its name in several folders

    @property
    def name(self) -> str:
        """The file name, or its path from the data root when the name is not unique in set V."""
        return self.key or Path(self.file).name


@dataclass(frozen=True)
class Copy:
    """A library clip derived from a judged original: ``key`` names the library item (as :meth:`SetV.key_of`
    does); a time ``t`` of the clip is ``t + offset_s`` on the original; ``end_s`` is where a cut ends on the
    original's timeline (``None``: the copy holds the whole original)."""

    key: str
    offset_s: float = 0.0
    end_s: float | None = None
    upright: bool = True
    """``False``: the copy shows the picture turned (people lie sideways), so truth judged on the upright original
    does not hold for faces."""

    def covers(self, start_s: float, end_s: float) -> bool:
        """The span (original's seconds) shares time with the copy; a whole copy covers every span."""
        return self.end_s is None or (start_s < self.end_s and end_s > self.offset_s)


@dataclass(frozen=True)
class SetV:
    root: Path
    files: list[VideoFile]
    subjects: dict[str, str]  # manifest id to file name, of every judged original
    sources: dict[str, str]  # manifest id to source id, of the same
    planted_text: tuple[
        dict[str, Any], ...
    ] = ()  # {video, string, start_s, end_s} of the burned-in strings
    ambiguous: dict[str, tuple[str, ...]] = field(
        default_factory=dict
    )  # a file name held in several folders, to its paths from the data root
    copies: dict[str, tuple[Copy, ...]] = field(
        default_factory=dict
    )  # a judged original's file name to the library clips derived from it
    origins: dict[str, tuple[str, Copy]] = field(
        default_factory=dict
    )  # a copy's key back to its judged original and the copy
    paths: dict[str, str] = field(
        default_factory=dict
    )  # a judged original's file name to its path from the data root

    def covering(self, original: str, start_s: float, end_s: float) -> list[Copy]:
        """The copies of a judged original whose time holds some of the span."""
        return [c for c in self.copies.get(original, ()) if c.covers(start_s, end_s)]

    def without_copy(self) -> list[str]:
        """The judged originals no library clip derives from: nothing the library holds can be scored on them."""
        return sorted(name for name, found in self.copies.items() if not found)

    def key_of(self, file_name: str, folder: str) -> str:
        """The name of the file the library serves as ``file_name`` in ``folder``: the name itself when set V
        holds it once, else the path of the one whose folder the served folder ends with (the longest)."""
        paths = self.ambiguous.get(file_name)
        if paths is None:
            return file_name
        here = folder.strip('/')
        fits = [
            p
            for p in paths
            if (d := PurePosixPath(p).parent.as_posix()) == here or here.endswith(f'/{d}')
        ]
        return max(fits, key=len) if fits else f'{here}/{file_name}'

    def of_kind(self, kind: str) -> list[VideoFile]:
        return [f for f in self.files if f.kind == kind]


def codec_class_of(facts: dict[str, Any]) -> str:
    """The decode class of probed ``facts``: ``h264_1080p``, ``hevc_4k_10bit``, ``hevc_hdr10``, ``av1``, ..."""
    codec = str(facts.get('video_codec', 'unknown'))
    transfer = facts.get('transfer')
    if codec == 'hevc' and transfer == 'smpte2084':
        return 'hevc_hdr10'
    if codec == 'hevc' and transfer == 'arib-std-b67':
        return 'hevc_hlg'
    height, width = int(facts.get('height', 0)), int(facts.get('width', 0))
    if codec == 'hevc' and width >= UHD_WIDTH and '10' in str(facts.get('pix_fmt', '')):
        return 'hevc_4k_10bit'
    if codec in {'av1', 'prores'}:
        return codec
    return f'{codec}_{height}p'


def _clip_cues(
    entry: dict[str, Any], by_id: dict[str, dict[str, Any]]
) -> tuple[tuple[str, tuple[Cue, ...]], ...]:
    track = entry.get('caption_track')
    if not track or not entry.get('captions'):
        return ()
    source = 'sidecar' if track in SIDECAR_SOURCES else track
    cues = entry['captions']
    side = by_id.get(f'{entry["id"]}_cues')
    if source == 'sidecar' and side is not None:
        cues = side['captions']
    return ((source, tuple((c['start_s'], c['end_s'], c['text']) for c in cues)),)


def _kind_of(entry: dict[str, Any]) -> str | None:
    """The kit's kind of a manifest entry, or ``None`` when the file is no library video or photo."""
    kind = entry['kind']
    if kind in {'source', 'derived'}:
        if (
            entry.get('derive', {}).get('op') in INTERMEDIATE_OPS
            or 'video_codec' not in entry['facts']
            or Path(entry['path']).suffix.lstrip('.').lower() not in ISO_CONTAINERS
        ):
            return None
        return 'clip'
    return {
        'video_crafted': 'crafted_bad',
        'motion': 'motion_good',
        'motion_crafted': 'motion_crafted',
        'live_still': 'live_collision' if entry.get('stem_collision') else 'live_still',
    }.get(kind)


def _video_file(
    entry: dict[str, Any], by_id: dict[str, dict[str, Any]], kind: str, names: dict[str, str]
) -> VideoFile:
    facts = entry['facts']
    live_clip = None
    if kind in {'live_still', 'live_collision'}:
        group = entry['live_group']
        live_clip = next(
            names[e['path']]
            for e in by_id.values()
            if e['kind'] == 'live_clip' and e.get('live_group') == group
        )
    return VideoFile(
        id=entry['id'],
        file=entry['path'],
        kind=kind,
        codec_class=codec_class_of(facts) if 'video_codec' in facts else 'none',
        duration_s=float(facts.get('duration_s', 0.0)),
        refusal_code=entry.get('expected_refusal'),
        live_clip=live_clip,
        container=Path(entry['path']).suffix.lstrip('.').lower() or 'mp4',
        audio_codec=facts.get('audio_codec'),
        derive_op=entry.get('derive', {}).get('op', ''),
        fps=float(facts.get('fps', 30.0)),
        caption_truth=_clip_cues(entry, by_id),
        key=entry['path'] if names[entry['path']] != Path(entry['path']).name else '',
    )


def _seek_s(entry: dict[str, Any]) -> float | None:
    """Seconds into its parent where a derived file starts (``-ss`` of ``derive.args``); ``None`` without one."""
    args = entry.get('derive', {}).get('args', [])
    return float(args[args.index('-ss') + 1]) if '-ss' in args else None


def _roots(
    entry: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
    offset_s: float = 0.0,
    cut: bool = False,
    ops: frozenset[str] = frozenset(),
) -> list[tuple[str, float, bool, frozenset[str]]]:
    """(id, seconds the file's time zero sits after the root's, whether a seek cut it, the derive operations on
    the way) of each video file ``entry`` derives from, following ``derived_from`` through derived files; an
    audio file is no source of the picture."""
    if entry['kind'] != 'derived':
        return [(entry['id'], offset_s, cut, ops)]
    seek = _seek_s(entry)
    here = ops | {entry.get('derive', {}).get('op', '')}
    return [
        root
        for parent_id in entry['derived_from']
        if by_id[parent_id]['kind'] in {'source', 'derived'}
        for root in _roots(
            by_id[parent_id], by_id, offset_s + (seek or 0.0), cut or seek is not None, here
        )
    ]


def _copies(
    entries: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    judged: list[dict[str, Any]],
    names: dict[str, str],
) -> dict[str, tuple[Copy, ...]]:
    """Per judged original (its file name): the library clips that are it or derive from it."""
    found: dict[str, list[Copy]] = {e['id']: [] for e in judged}
    for e in entries:
        if _kind_of(e) != 'clip':
            continue
        length = float(e['facts'].get('duration_s', 0.0))
        for root, offset, cut, ops in _roots(e, by_id):
            if root not in found:
                continue
            held = length
            looped = bool(ops & LOOPED_OPS)  # the picture repeats after the original's end
            if looped:
                held = min(length, float(by_id[root]['facts'].get('duration_s', length)) - offset)
            found[root].append(
                Copy(
                    names[e['path']],
                    offset,
                    offset + held if cut or looped else None,
                    upright=not ops & SIDEWAYS_OPS,
                )
            )
    return {names[by_id[i]['path']]: tuple(c) for i, c in found.items()}


def _planted(entries: list[dict[str, Any]], names: dict[str, str]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            'video': names[e['path']],
            'string': s['text'],
            'start_s': s['start_s'],
            'end_s': s['end_s'],
        }
        for e in entries
        for s in e.get('text_spans', [])
    )


def load_set_v(path: Path, root: Path | None = None) -> SetV:
    """Read DV14's manifest (``path``) of the data folder ``root`` (default: the manifest's folder); an invalid
    manifest stops the run (exit 8)."""
    doc = load_manifest(path)
    errors = validate_manifest(doc)
    if errors:
        refuse(f'{path} is not a valid set V manifest: {"; ".join(errors[:5])}')
    by_id = {e['id']: e for e in doc['files']}
    held = Counter(Path(e['path']).name for e in doc['files'])
    names = {
        e['path']: Path(e['path']).name if held[Path(e['path']).name] == 1 else e['path']
        for e in doc['files']
    }
    ambiguous: dict[str, list[str]] = {}
    for e in doc['files']:
        if held[Path(e['path']).name] > 1:
            ambiguous.setdefault(Path(e['path']).name, []).append(e['path'])
    files = [
        _video_file(e, by_id, kind, names)
        for e in doc['files']
        if (kind := _kind_of(e)) is not None
    ]
    judged = truth_subjects(doc['files'])
    copies = _copies(doc['files'], by_id, judged, names)
    return SetV(
        root=root or path.parent,
        files=files,
        subjects={e['id']: names[e['path']] for e in judged},
        sources={e['id']: e['source_id'] for e in judged},
        planted_text=_planted(doc['files'], names),
        ambiguous={n: tuple(ps) for n, ps in ambiguous.items()},
        copies=copies,
        origins={c.key: (name, c) for name, found in copies.items() for c in found},
        paths={names[e['path']]: e['path'] for e in judged},
    )


def _read(path: Path) -> Any:
    if not path.is_file():
        refuse(f'{path} is missing: the judge has not written the truth yet')
    return read_json(path)


def _subject_docs(folder: Path, set_v: SetV) -> list[dict[str, Any]]:
    """The truth documents of the judged clips (a clip with no document is not judged yet)."""
    docs = []
    for subject in sorted(set_v.subjects):
        path = folder / f'{subject}.json'
        if not path.is_file():
            continue
        doc = read_json(path)
        errors = truth_errors(doc)
        if errors:
            refuse(f'{path}: {"; ".join(errors[:5])}')
        docs.append(doc)
    if not docs:
        refuse(f'{folder} holds no judged clip: the judge has not written the truth yet')
    return docs


def _frames(folder: Path, set_v: SetV) -> list[dict[str, Any]]:
    step = TRUTH_INTERVAL_S
    return [
        {
            'video': set_v.subjects[doc['subject']],
            't_s': frame['t_s'],
            'file': f'{FRAMES_FOLDER}/{doc["subject"]}/{round(frame["t_s"] / step) + 1:05d}.jpg',
        }
        for doc in _subject_docs(folder, set_v)
        for frame in doc['frames']
        if frame['status'] != 'open'
    ]


def _moments(folder: Path, set_v: SetV) -> list[dict[str, Any]]:
    doc = _read(folder / 'moment_truth.json')
    return [
        {
            'query_id': q['query_id'],
            'query': q['text'],
            'spans': [
                {
                    'video': set_v.subjects[s['subject']],
                    'start_s': s['start_s'],
                    'end_s': s['end_s'],
                }
                for s in q['spans']
                if s['subject'] in set_v.subjects
            ],
        }
        for q in doc['queries']
    ]


PEOPLE_FACES_NAME = 'people_faces.json'


def _people_faces(folder: Path, set_v: SetV) -> list[dict[str, Any]]:
    """The judged frames that hold a face a judge named (``people_faces.json``: ``{min_face_px, faces: [{clip,
    t_s, size_px}]}``, the faces of DV14c round 2 that carry an identity): one ``{video, t_s}`` per face of at
    least ``min_face_px`` of a judged clip. A truth folder without the file has none."""
    path = folder / PEOPLE_FACES_NAME
    if not path.is_file():
        return []
    doc = read_json(path)
    return [
        {'video': set_v.subjects[f['clip']], 't_s': f['t_s']}
        for f in doc['faces']
        if f['clip'] in set_v.subjects and f['size_px'] >= doc['min_face_px']
    ]


PEOPLE_STILLS_NAME = 'people_stills.json'


def _people_stills(folder: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """``people_stills.json`` (``{stills: [{video, label, t_s, file}]}``, written by the people row's
    ``--prepare``): the stills cut from each judged person's own clip, by (video file name, letter)."""
    path = folder / PEOPLE_STILLS_NAME
    found: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if path.is_file():
        for still in read_json(path)['stills']:
            found.setdefault((still['video'], still['label']), []).append(still)
    return found


def _spans(folder: Path, set_v: SetV, key: str, field_name: str) -> list[dict[str, Any]]:
    """The judged spans of one kind. A person's letter is the judge's name inside one clip (``A`` is a different
    person in every clip), so a people span's label is the clip and the letter together."""
    stills = _people_stills(folder) if key == 'people_spans' else {}
    rows = []
    for doc in _subject_docs(folder, set_v):
        video = set_v.subjects[doc['subject']]
        for s in doc[key]:
            row = {
                'video': video,
                field_name: s['value'],
                'start_s': s['start_s'],
                'end_s': s['end_s'],
            }
            if key == 'people_spans':
                mine = stills.get((video, s['value']), [])
                row |= {
                    'label': f'{video}:{s["value"]}',
                    'live_action': set_v.sources[doc['subject']] in LIVE_ACTION_SOURCES,
                    'stills': [*s.get('stills', []), *(x['file'] for x in mine)],
                    'still_times': [x['t_s'] for x in mine],
                }
            rows.append(row)
    return rows


@dataclass(frozen=True)
class ObjectTruth:
    """DV14b's object truth: the queries and each clip's judged chunks, by file name."""

    queries: list[dict[str, Any]]  # {query, class_name, clips: [{video, spans}]}
    chunks: dict[str, list[dict[str, Any]]]  # video file name to [{start_s, end_s, classes}]


def object_truth(folder: Path | None, set_v: SetV) -> ObjectTruth:
    """``object_queries.json`` (40 ``{query, class_name, clips: [{id, spans}]}``) and ``objects/<clip id>.json``
    (``{schema: op-setv-objects-1, chunk_s, chunks: [{start_s, end_s, classes}]}``) of the truth folder."""
    if folder is None:
        refuse('the objects row needs --truth (the truth folder of video set V)')
    name_of = {f.id: f.name for f in set_v.files}
    queries = []
    chunks: dict[str, list[dict[str, Any]]] = {}
    doc = _read(folder / 'object_queries.json')
    for q in doc['queries'] if isinstance(doc, dict) else doc:
        clips = [
            {'video': name_of[c['id']], 'spans': c.get('spans', [])}
            for c in q['clips']
            if c['id'] in name_of
        ]
        queries.append({'query': q['query'], 'class_name': q['class_name'], 'clips': clips})
        for c in clips:
            clip_id = next(i for i, n in name_of.items() if n == c['video'])
            if c['video'] not in chunks:
                chunks[c['video']] = _read(folder / 'objects' / f'{clip_id}.json')['chunks']
    return ObjectTruth(queries, chunks)


def truth_rows(folder: Path | None, set_v: SetV | None, name: str) -> list[dict[str, Any]]:
    """The rows of one truth kind (``frames``, ``moments``, ``planted_text``, ``natural_text``, ``people``) from DV14's truth folder."""
    if folder is None or set_v is None:
        refuse(f'the {name} truth needs --truth (the truth folder of video set V) and --set-v')
    if name == 'frames':
        return _frames(folder, set_v)
    if name == 'moments':
        return _moments(folder, set_v)
    if name == 'people_frames':
        return [
            {'video': set_v.subjects[doc['subject']], 't_s': f['t_s'], 'people': f['people']}
            for doc in _subject_docs(folder, set_v)
            for f in doc['frames']
            if f['status'] != 'open'
        ]
    if name == 'people_faces':
        return _people_faces(folder, set_v)
    if name == 'planted_text':
        return list(set_v.planted_text)
    if name == 'natural_text':
        return _spans(folder, set_v, 'text_spans', 'string')
    if name == 'people':
        return _spans(folder, set_v, 'people_spans', 'label')
    raise ValueError(f'unknown truth kind {name}')
