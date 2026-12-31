"""A fake OpenAI-compatible endpoint that refuses some pictures or every request, and the real
``VlmLabeler`` over it. A crop's "JPEG" is ``jpeg-<name>``, so the endpoint knows what it was sent; a
real JPEG (the probe's neutral picture) reads as ``neutral``."""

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
    failing: dict[str, int | type[httpx.TransportError]] = field(default_factory=dict)
    """``{name: status or transport error}`` for a request that holds that picture and no refused one."""
    refuses_param: str | None = None
    """Any request with this parameter is refused with 400 (a ``response_format`` it lacks)."""
    no_pictures: bool = False
    """Any request holding a picture is refused with 400 (a model without vision)."""
    refuses_text: str | None = None
    """A request whose prompt holds these words is refused with ``picture_status``, whatever its
    pictures (a flagged class name, a class list longer than the context)."""
    refuses_above: tuple[int, int] | None = None
    """``(max_tokens, status)``: a request asking for more than that gets ``status`` (a balance
    or a rate limit that holds a small call and not a large one)."""
    visible: bool = True
    """What the replies say about a region being visible."""
    error_in_200: dict[str, Any] | None = None
    """Every request is answered 200 with this ``error`` object and no ``choices``."""
    payloads: list[dict[str, Any]] = field(default_factory=list)
    calls: list[list[str]] = field(default_factory=list)
    """The picture names of every chat request, in order (``[]`` for a request without one)."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.payloads.append(payload)
        content = payload['messages'][-1]['content']
        names = [
            _name(part['image_url']['url'])
            for part in (content if isinstance(content, list) else [])
            if part['type'] == 'image_url'
        ]
        self.calls.append(names)
        refusal = self._refusal(payload, names, request)
        if refusal is not None:
            return refusal
        for name, failure in self.failing.items():
            if name in names:
                if isinstance(failure, int):
                    return self._error(failure, 'the provider says no')
                raise failure('failed', request=request)
        self.answered += 1
        if names in ([], ['neutral']):
            return self._reply('OK')
        entries = [
            {
                'img': i,
                'class': 'widget',
                'confidence': 'high',
                'region_visible': self.visible,
                'region_boxes': [],
            }
            for i, _ in enumerate(names, start=1)
        ]
        return self._reply(json.dumps({'results': entries} if len(names) > 1 else entries[0]))

    def _refusal(
        self, payload: dict[str, Any], names: list[str], request: httpx.Request
    ) -> httpx.Response | None:
        """The answer of a request that is not served, else ``None``."""
        if self.status is not None:
            return self._error(self.status, 'the provider says no')
        if self.runs_out is not None and self.answered >= self.runs_out[0]:
            status = self.runs_out[1]
            extra = self.body_429 if status == 429 else {}
            return self._error(status, 'the provider says no', **extra)
        if self.down & set(names):
            raise httpx.ConnectError('down', request=request)
        if (self.no_pictures and names) or (self.refuses_param in payload):
            return self._error(400, 'the provider does not take this')
        if self.refuses_text is not None and self.refuses_text in _prompt(payload):
            return self._error(self.picture_status, 'the provider refuses this text')
        if self.refuses_above is not None and payload['max_tokens'] > self.refuses_above[0]:
            return self._error(self.refuses_above[1], 'the provider says no')
        if self.error_in_200 is not None:
            return httpx.Response(200, json={'error': self.error_in_200})
        if self.bad & set(names):
            return self._error(self.picture_status, 'the provider refuses this image')
        return None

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


def _name(data_url: str) -> str:
    raw = base64.b64decode(data_url.partition(',')[2])
    return 'neutral' if raw.startswith(b'\xff\xd8') else raw.decode()[len('jpeg-') :]


def _prompt(payload: dict[str, Any]) -> str:
    """Every word of the request's text parts."""
    texts: list[str] = []
    for message in payload['messages']:
        content = message['content']
        parts = content if isinstance(content, list) else [{'type': 'text', 'text': content}]
        texts += [part['text'] for part in parts if part['type'] == 'text']
    return '\n'.join(texts)


def jpeg(name: str) -> bytes:
    return f'jpeg-{name}'.encode()
