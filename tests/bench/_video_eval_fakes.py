"""Fakes and fixtures shared by the library_eval_video tests: a manifest, an API, a fetcher, an ffmpeg."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from scripts.bench import _video_eval_ctx as ve_ctx, _video_set_v_input as vin


# set V's manifest, as DV14 writes it

FACTS = {
    'h264_1080p': {'video_codec': 'h264', 'width': 1920, 'height': 1080, 'pix_fmt': 'yuv420p'},
    'hevc_4k_10bit': {
        'video_codec': 'hevc',
        'width': 3840,
        'height': 2160,
        'pix_fmt': 'yuv420p10le',
    },
    'hevc_hdr10': {'video_codec': 'hevc', 'width': 3840, 'height': 2160, 'transfer': 'smpte2084'},
    'hevc_hlg': {'video_codec': 'hevc', 'width': 3840, 'height': 2160, 'transfer': 'arib-std-b67'},
    'av1': {'video_codec': 'av1', 'width': 1920, 'height': 1080},
    'prores': {'video_codec': 'prores', 'width': 1920, 'height': 1080},
}
DV_KIND = {
    'clip': 'source',
    'crafted_bad': 'video_crafted',
    'motion_good': 'motion',
    'motion_crafted': 'motion_crafted',
    'live_still': 'live_still',
    'live_collision': 'live_still',
}


def dv_entry(entry_id: str, path: str, kind: str, **extra: Any) -> dict[str, Any]:
    """A complete entry of DV14's manifest (every key ``validate_manifest`` requires)."""
    return {
        'id': entry_id,
        'path': path,
        'kind': kind,
        'source_id': 'commons',
        'source_url': 'https://commons.wikimedia.org/wiki/File:x',
        'licence': 'CC0-1.0',
        'licence_basis': 'api',
        'author': 'someone',
        'sha256': 'a' * 64,
        'size': 1,
        'truth_ok': True,
        'facts': {},
    } | extra


def _dv_entries(e: dict[str, Any]) -> list[dict[str, Any]]:
    """A kit-style row (``file_entry``) as the entries DV14's manifest holds for it."""
    facts = FACTS[e['codec_class']] | {'duration_s': e['duration_s'], 'fps': e.get('fps', 30.0)}
    extra: dict[str, Any] = {}
    out: list[dict[str, Any]] = []
    if e.get('refusal_code'):
        extra['expected_refusal'] = e['refusal_code']
    if e['kind'] in {'live_still', 'live_collision'}:
        group = {'live_group': e['id']}
        out.append(
            dv_entry(
                f'{e["id"]}_clip',
                e.get('live_clip', f'{e["id"]}.mov'),
                'live_clip',
                facts=facts,
                **group,
            )
        )
        extra |= group | {'stem_collision': e['kind'] == 'live_collision'}
    if e['kind'] == 'clip':
        extra['facts'] = facts
    for source, cues in e.get('caption_truth', []):
        extra['caption_track'] = source if source == 'embedded' else 'srt'
        extra['captions'] = [{'start_s': s, 'end_s': f, 'text': x} for s, f, x in cues]
    extra |= {k: e[k] for k in ('source_id', 'truth_ok', 'text_spans') if k in e}
    out.append(dv_entry(e['id'], e['file'], DV_KIND[e['kind']], **extra))
    return out


def manifest(tmp_path: Path, files: list[dict[str, Any]]) -> Path:
    """Write DV14's manifest of kit-style rows; a row without ``codec_class`` is written as it is."""
    entries = [d for e in files for d in (_dv_entries(e) if 'codec_class' in e else [e])]
    path = tmp_path / 'video_set_v.json'
    path.write_text(json.dumps({'schema': 1, 'set': 'video_set_v', 'tools': {}, 'files': entries}))
    return path


def file_entry(fid: str, **kw: Any) -> dict[str, Any]:
    return {
        'id': fid,
        'file': f'{fid}.mp4',
        'kind': 'clip',
        'codec_class': 'h264_1080p',
        'duration_s': 10.0,
    } | kw


# fakes


class FakeApi:
    """GET answers by path (a list is served in turn); POST answers by path; every call is recorded."""

    def __init__(self, gets: dict[str, Any], posts: dict[str, Any] | None = None) -> None:
        self.gets, self.posts = gets, posts or {}
        self.calls: list[tuple[str, str, Any]] = []
        self.put_answer: Any = lambda path, body: {}

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append(('GET', path, params))
        found = self.gets[path]
        if isinstance(found, list):
            return found.pop(0) if len(found) > 1 else found[0]
        return found(params) if callable(found) else found

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('POST', path, body))
        found = self.posts[path]
        return found(body) if callable(found) else found

    def put(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('PUT', path, body))
        return self.put_answer(path, body)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('PATCH', path, body))
        return {'level': body.get('level', 'hide')}


class FakeFetch:
    def __init__(self, texts: dict[str, str] | None = None) -> None:
        self.texts: dict[str, Any] = texts or {}

    def get_text(self, path: str) -> str:
        return self.texts[path]

    def get_file(self, path: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.texts.get(path, 'x').encode())
        return dest

    def get_url_text(self, url: str) -> str:
        text = self.texts[url]
        return str(text.pop(0) if isinstance(text, list) else text)


def tile(image_id: str, **kw: Any) -> dict[str, Any]:
    return {
        'image_id': image_id,
        'media_kind': 'video',
        'taken_local': '2026-01-01T10:00:00',
        'duration_s': 10.0,
        'motion_url': None,
    } | kw


def detail(name: str, **kw: Any) -> dict[str, Any]:
    return {
        'file_name': name,
        'poster_url': '/p',
        'analysis': {'state': 'done', 'refusal': None, 'poster_t_s': 1.0},
    } | kw


def library(tiles: list[dict[str, Any]], names: dict[str, str]) -> dict[str, Any]:
    gets: dict[str, Any] = {
        '/library/timeline/buckets': {'buckets': [{'key': '2026-01'}], 'undated_count': 0},
        '/library/timeline/photos': {'photos': tiles, 'next_cursor': None},
    }
    gets.update({f'/library/videos/{i}': detail(n) for i, n in names.items()})
    return gets


JUDGED_VIDEOS = (
    'a',
    'b',
    'v0',
)  # the clips truth rows name; each is a judged original of the default set


def make_ctx(api: Any, set_v: Any, tmp_path: Path, **kw: Any) -> ve_ctx.Ctx:
    if set_v is None:
        set_v = vin.load_set_v(manifest(tmp_path, [file_entry(v) for v in JUDGED_VIDEOS]))
    kw.setdefault('run_ffprobe', FakeFfprobe())
    return ve_ctx.Ctx(api=api, fetch=kw.pop('fetch', FakeFetch()), set_v=set_v, work=tmp_path, **kw)


def _subject(video: str) -> str:
    return Path(video).stem


def write_truth(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    """DV14's truth folder for kit-style rows of one kind: ``<clip>.json`` per video (frames, text and
    people spans) or ``moment_truth.json``. A clip's id is its file stem."""
    if name == 'moments':
        queries = [
            {
                'query_id': r['query_id'],
                'text': r['query'],
                'labels': [],
                'spans': [
                    {'subject': _subject(s['video']), **{k: s[k] for k in ('start_s', 'end_s')}}
                    for s in r['spans']
                ],
            }
            for r in rows
        ]
        (tmp_path / 'moment_truth.json').write_text(json.dumps({'schema': 1, 'queries': queries}))
        return tmp_path
    for subject in dict.fromkeys(_subject(r['video']) for r in rows):
        mine = [r for r in rows if _subject(r['video']) == subject]
        doc = {
            'schema': 1, 'subject': subject, 'interval_s': 2.0, 'open_frames': 0, 'label_spans': [],
            'people_spans': [], 'text_spans': [], 'same_person_pairs': [], 'frames': [],
        }  # fmt: skip
        if name == 'frames':
            doc['frames'] = [
                {'t_s': r['t_s'], 'status': 'confirmed', 'labels': [], 'people': [], 'text': []}
                for r in mine
            ]
        if name == 'people':
            doc['frames'] = [
                {
                    't_s': float(t),
                    'status': 'confirmed',
                    'labels': [],
                    'people': [r['label']],
                    'text': [],
                }
                for r in mine
                for t in range(int(r['start_s']), int(r['end_s']), 2)
            ]
        key = {'text': 'text_spans', 'people': 'people_spans'}.get(name)
        if key:
            field = 'string' if name == 'text' else 'label'
            doc[key] = [
                {'value': r[field], 'start_s': r['start_s'], 'end_s': r['end_s']}
                | ({'stills': r['stills']} if 'stills' in r else {})
                for r in mine
            ]
        (tmp_path / f'{subject}.json').write_text(json.dumps(doc))
    if name == 'people':
        (tmp_path / 'people_faces.json').write_text(
            json.dumps(
                {
                    'schema': 1,
                    'min_face_px': 40.0,
                    'faces': [
                        {'clip': _subject(r['video']), 't_s': float(t), 'size_px': 80.0}
                        for r in rows
                        if r.get('face', True)
                        for t in range(int(r['start_s']), int(r['end_s']), 2)
                    ],
                }
            )
        )
    return tmp_path


def search_answer(by_q: Any) -> Any:
    return lambda params: {'photos': by_q(params['q']) if callable(by_q) else by_q}


class FakeFfmpeg:
    """Stands in for the ffmpeg CLI: writes the files each filter graph would write, from canned text."""

    def __init__(self, speech: str = '-20', mix: str = '-26', ssim: float = 0.97) -> None:
        self.calls: list[list[str]] = []
        self.loud = {'speech': speech, 'mix': mix}
        self.ssim = ssim

    def __call__(self, argv: list[str]) -> None:
        self.calls.append(argv)
        joined = ' '.join(argv)
        if 'ebur128' in joined:
            out = re.search(r'file=(\S+)', joined)
            assert out
            kind = 'mix' if 'render.mp4' in joined else 'speech'
            lufs = self.loud[kind]
            Path(out.group(1)).write_text(
                f'frame:0 pts:0 pts_time:0\nlavfi.r128.M={lufs}\nframe:1 pts:1 pts_time:1\nlavfi.r128.M={lufs}\n'
            )
        elif 'ssim=' in joined:
            stats = re.search(r'stats_file=(\S+)', joined)
            assert stats
            Path(stats.group(1)).write_text(f'n:1 Y:1 U:1 V:1 All:{self.ssim} (10.0)\n')
        else:
            Path(argv[-1]).write_bytes(b'frame')


class FakeFfprobe:
    """Stands in for ffprobe: the streams and container tags of a file, by its name (a file nothing is said of
    has one video and one audio stream and a container ``creation_time``)."""

    def __init__(self, silent: tuple[str, ...] = (), undated: tuple[str, ...] = ()) -> None:
        self.silent = silent
        self.undated = undated
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> str:
        self.calls.append(argv)
        name = Path(argv[-1]).name
        streams = [{'codec_type': 'video', 'width': 640}]
        if name not in self.silent:
            streams.append({'codec_type': 'audio'})
        tags = {} if name in self.undated else {'creation_time': '2019-05-01T10:00:00.000000Z'}
        return json.dumps({'streams': streams, 'format': {'duration': '60.0', 'tags': tags}})
