"""The in-process fake VLM the sweep's labeling routes talk to, and the environment the isolation
tests share (the app, the project records, the captured events and the database connections)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx


if TYPE_CHECKING:
    from pathlib import Path


_FAKE_VLM_HOST = 'vlm.leak-test'


def _fake_vlm_reply(request: httpx.Request) -> httpx.Response:
    """An OpenAI-shaped chat completion answering every image in the
    request with one confident verdict: the first catalog class, region
    visible and verified, a short text read."""
    payload = json.loads(request.content or b'{}')
    n_images = sum(
        1
        for message in payload.get('messages', [])
        if isinstance(message.get('content'), list)
        for part in message['content']
        if isinstance(part, dict) and part.get('type') == 'image_url'
    )
    answers = [
        {
            'img': i + 1,
            'class_id': 0,
            'confidence': 'high',
            'region_visible': True,
            'is_region': True,
            'is_plate': True,
            'region_text': 'AB12',
            'text': 'AB12',
            'reason': 'clear',
        }
        for i in range(max(n_images, 1))
    ]
    body = {
        'id': 'leak-test',
        'object': 'chat.completion',
        'model': payload.get('model', 'fake'),
        'choices': [
            {
                'index': 0,
                'message': {'role': 'assistant', 'content': json.dumps(answers)},
                'finish_reason': 'stop',
            }
        ],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    }
    return httpx.Response(200, json=body, request=request)


@dataclass
class LeakEnv:
    app: Any
    records: dict[str, Any]
    own_dirs: dict[str, list[Path]]
    root: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    pg_ids: dict[str, dict[str, str]] = field(default_factory=dict)
    pg_conninfo: str = ''
    pg_app_conninfo: str = ''
