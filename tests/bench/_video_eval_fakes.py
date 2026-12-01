"""Fakes and fixtures shared by the library_eval_video tests: a manifest, an API, a fetcher, an ffmpeg."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from scripts.bench import library_eval_video as ev


# set V's manifest


def manifest(tmp_path: Path, files: list[dict[str, Any]]) -> Path:
    path = tmp_path / 'video_set_v.json'
    path.write_text(json.dumps({'root': str(tmp_path), 'files': files}))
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


def make_ctx(api: Any, set_v: Any, tmp_path: Path, **kw: Any) -> ev.Ctx:
    return ev.Ctx(api=api, fetch=kw.pop('fetch', FakeFetch()), set_v=set_v, work=tmp_path, **kw)


def write_truth(tmp_path: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    (tmp_path / f'{name}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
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
