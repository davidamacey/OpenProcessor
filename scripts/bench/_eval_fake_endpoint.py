#!/usr/bin/env python3
"""A recording OpenAI-compatible endpoint and the reader of its record (lane EK10, the ``privacy`` row).

    python -I scripts/bench/_eval_fake_endpoint.py --record <file.jsonl> [--host 0.0.0.0] [--port 8000]

It answers ``GET /v1/models`` and ``POST /v1/chat/completions`` with a fixed text (a JSON rule when the
request asks for JSON) and appends every request body, as received, to ``--record`` before it answers. A request
it cannot record gets a 500 and a body it cannot parse is recorded as ``unparsed``, so the reader never mistakes
a lost request for a clean one: ``read_recording`` raises ``RecordingError`` for a missing file, a line that is
not JSON and an ``unparsed`` entry, and the row then reports "not measured" (exit 8), never a pass.

At the gate it is a service of the gate stack, so its locality is ``compose`` (on this host): the live row
proves the on-host branch only; the hosted and ``private`` branches are the database-backed tests.

Standard library only: it runs in a bare Python image.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


CHAT_PATH = '/v1/chat/completions'
MODELS_PATH = '/v1/models'
MODEL_NAME = 'recording-fake'
CANNED_TEXT = 'A stand-in answer from the recording endpoint.'
CANNED_RULE = '{"match": "all", "rules": []}'
MAX_BODY_BYTES = 32 * 1024 * 1024
IMAGE_PLACEHOLDER = '<image bytes>'
JPEG_MAGIC = b'\xff\xd8\xff'
_NON_WORD = re.compile(r'[^a-z0-9]+')


class RecordingError(RuntimeError):
    """The record cannot be trusted: it is missing, a line is not JSON, or a request was not parsed."""


@dataclass(frozen=True)
class Recorded:
    """One request the endpoint received."""

    seq: int
    path: str
    body: dict[str, Any]


# ------------------------------------------------------------------ the server


class Recorder:
    """Appends one JSON line per request; the lock keeps the lines whole (the server is threaded)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._seq = 0
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, request_path: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            line = json.dumps({'seq': self._seq, 'path': request_path, 'body': body})
            with self._path.open('a', encoding='utf-8') as handle:
                handle.write(line + '\n')
                handle.flush()
                os.fsync(handle.fileno())


def _reply_text(body: dict[str, Any]) -> str:
    asked = body.get('response_format')
    if isinstance(asked, dict) and asked.get('type') in ('json_schema', 'json_object'):
        return CANNED_RULE
    return CANNED_TEXT


def make_handler(recorder: Recorder) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip('/') == MODELS_PATH:
                self._send(200, {'object': 'list', 'data': [{'id': MODEL_NAME, 'object': 'model'}]})
            else:
                self._send(404, {'error': 'not found'})

        def do_POST(self) -> None:
            if self.path != CHAT_PATH:
                self._send(404, {'error': 'not found'})
                return
            length = int(self.headers.get('Content-Length') or 0)
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(413, {'error': 'body missing or too large'})
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw)
                parsed = isinstance(body, dict)
            except ValueError:
                parsed = False
            entry = body if parsed else {'unparsed': True}
            try:
                recorder.append(self.path, entry)
            except OSError:
                self._send(500, {'error': 'the request could not be recorded'})
                return
            if not parsed:
                self._send(400, {'error': 'not a JSON object'})
                return
            self._send(
                200,
                {
                    'id': 'chatcmpl-recording',
                    'object': 'chat.completion',
                    'model': MODEL_NAME,
                    'choices': [
                        {
                            'index': 0,
                            'message': {'role': 'assistant', 'content': _reply_text(body)},
                            'finish_reason': 'stop',
                        }
                    ],
                },
            )

        def log_message(self, *args: Any) -> None:
            del args  # never a request line in a log: the record file is the only copy

    return Handler


def serve(record: Path, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(Recorder(record)))
    server.serve_forever()


# ------------------------------------------------------------------ the reader


def read_recording(path: Path) -> list[Recorded]:
    """Every recorded request, in order; ``RecordingError`` when the record cannot be trusted."""
    if not path.is_file():
        raise RecordingError(f'the recording {path} does not exist')
    out: list[Recorded] = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            body = row['body']
            entry = Recorded(int(row['seq']), str(row['path']), body)
        except (ValueError, KeyError, TypeError) as exc:
            raise RecordingError(f'{path} line {number} is not a recorded request') from exc
        if not isinstance(body, dict) or body.get('unparsed'):
            raise RecordingError(f'{path} line {number}: a request body was not parsed')
        out.append(entry)
    return out


def fold(text: str) -> str:
    """Lower case, no accents, every run of other characters one space: the matching form of a text."""
    plain = unicodedata.normalize('NFKD', text)
    plain = ''.join(c for c in plain if not unicodedata.combining(c)).casefold()
    return _NON_WORD.sub(' ', plain).strip()


def _walk_images(node: Any, found: list[str]) -> None:
    if isinstance(node, dict):
        if node.get('type') == 'image_url':
            url = node.get('image_url')
            found.append(str(url.get('url', '')) if isinstance(url, dict) else str(url))
            return
        for value in node.values():
            _walk_images(value, found)
    elif isinstance(node, list):
        for value in node:
            _walk_images(value, found)
    elif isinstance(node, str) and node.startswith('data:image/'):
        found.append(node)


def image_urls(body: dict[str, Any]) -> list[str]:
    """The pictures in a request: every ``image_url`` part and every bare ``data:image`` string."""
    found: list[str] = []
    _walk_images(body, found)
    return found


def image_bytes(url: str) -> bytes | None:
    """The bytes of a ``data:`` URL (base64), or None for a link or anything undecodable."""
    import base64
    import binascii

    head, _, payload = url.partition(',')
    if not head.startswith('data:') or ';base64' not in head:
        return None
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None


def has_jpeg(body: dict[str, Any]) -> bool:
    """Whether any picture of the request is a JPEG (by its first bytes)."""
    return any((image_bytes(u) or b'').startswith(JPEG_MAGIC) for u in image_urls(body))


def _without_pictures(node: Any) -> Any:
    if isinstance(node, dict):
        if node.get('type') == 'image_url':
            return {'type': 'image_url', 'image_url': IMAGE_PLACEHOLDER}
        return {k: _without_pictures(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_without_pictures(v) for v in node]
    if isinstance(node, str) and node.startswith('data:image/'):
        return IMAGE_PLACEHOLDER
    return node


def body_text(body: dict[str, Any]) -> str:
    """The folded text of the whole request, picture bytes left out (keys and values both)."""
    return fold(json.dumps(_without_pictures(copy.deepcopy(body)), ensure_ascii=False))


def find_needles(body: dict[str, Any], needles: dict[str, list[str]]) -> dict[str, list[str]]:
    """The needles of each kind found in the request as whole words (``{kind: [needle, ...]}``, hits only)."""
    haystack = f' {body_text(body)} '
    hits: dict[str, list[str]] = {}
    for kind, words in needles.items():
        found = [w for w in words if (key := fold(w)) and f' {key} ' in haystack]
        if found:
            hits[kind] = found
    return hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        '--record', type=Path, required=True, help='the JSONL file every request is appended to'
    )
    ap.add_argument(
        '--host', default='127.0.0.1', help='the gate stack passes 0.0.0.0 (its own network)'
    )
    ap.add_argument('--port', type=int, default=8000)
    args = ap.parse_args(argv)
    serve(args.record, args.host, args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
