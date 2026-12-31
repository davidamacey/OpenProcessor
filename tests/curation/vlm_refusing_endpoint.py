"""A fake OpenAI-compatible endpoint that refuses some pictures or every request, and the real
``VlmLabeler`` over it. A crop's "JPEG" is ``jpeg-<name>``, so the endpoint knows what it was sent."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.services.labeling.vlm_client import VlmIdentity
from src.services.labeling.vlm_labeler import VlmLabeler


@dataclass
class RefusingEndpoint:
    bad: set[str] = field(default_factory=set)
    """A request holding one of these pictures is refused with ``picture_status``."""
    picture_status: int = 400
    status: int | None = None
    """Every request, the health probe included, is answered with this status."""
    runs_out: tuple[int, int] | None = None
    """``(n, status)``: after ``n`` answered requests every later one, probe included, gets
    ``status`` (credit or a spend limit used up in the middle of a batch)."""
    answered: int = 0
    body_429: dict[str, Any] = field(default_factory=dict)
    """Extra fields of the ``error`` object of a 429."""
    down: set[str] = field(default_factory=set)
    """A request holding one of these pictures fails with a connection error."""
    calls: list[list[str]] = field(default_factory=list)
    """The picture names of every chat request, in order (``[]`` for the health probe)."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        content = json.loads(request.content)['messages'][-1]['content']
        names = [
            base64.b64decode(part['image_url']['url'].partition(',')[2]).decode()[len('jpeg-') :]
            for part in (content if isinstance(content, list) else [])
            if part['type'] == 'image_url'
        ]
        self.calls.append(names)
        if self.status is not None:
            return self._error(self.status, 'the provider says no')
        if self.runs_out is not None and self.answered >= self.runs_out[0]:
            status = self.runs_out[1]
            extra = self.body_429 if status == 429 else {}
            return self._error(status, 'the provider says no', **extra)
        if self.down & set(names):
            raise httpx.ConnectError('down', request=request)
        if self.bad & set(names):
            return self._error(self.picture_status, 'the provider refuses this image')
        self.answered += 1
        if not names:
            return self._reply('OK')
        entries = [
            {
                'img': i,
                'class': 'widget',
                'confidence': 'high',
                'region_visible': True,
                'region_boxes': [],
            }
            for i, _ in enumerate(names, start=1)
        ]
        return self._reply(json.dumps({'results': entries} if len(names) > 1 else entries[0]))

    @staticmethod
    def _error(status: int, message: str, **extra: Any) -> httpx.Response:
        return httpx.Response(status, json={'error': {'message': message, **extra}})

    @staticmethod
    def _reply(content: str) -> httpx.Response:
        return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})

    def labeler(self, **kwargs: Any) -> VlmLabeler:
        return VlmLabeler(
            base_url='http://vlm.invalid/v1',
            model='m',
            client=httpx.AsyncClient(transport=httpx.MockTransport(self)),
            requests_per_second=1000.0,
            usage_source=None,
            identity=VlmIdentity('env@1', 'm'),
            **kwargs,
        )


def jpeg(name: str) -> bytes:
    return f'jpeg-{name}'.encode()
