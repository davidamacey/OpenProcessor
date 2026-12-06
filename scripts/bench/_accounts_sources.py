"""Callers of the app with their own source address, for the ``proxy_address`` row (lane EK13).

Docker's published port rewrites a host-local source address before nginx sees it, so two clients on the host cannot
be told apart through it. Two containers on two Docker networks that both reach the edge can: each connects
to the edge by its name on its own network, nothing translates the address, and nginx sees the container's. A sender
returns the source address the edge saw and the status of the sign-in it made.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

from scripts.bench._accounts_direct import run_snippet
from scripts.bench._accounts_http import Client


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from scripts.bench._accounts_ctx import Ctx
    from scripts.bench._accounts_stack import Stack

EDGE_INTERNAL_PORT = 8080  # the port nginx listens on inside its container (frontend/Dockerfile)

# One sign-in made from inside a container. The edge's certificate is for its public name and is not what is
# under test here, so it is not verified; the address nginx sees is the container's own.
SNIPPET = """
import json, socket, ssl, sys, urllib.error, urllib.parse, urllib.request
a = json.loads(sys.argv[1])
target = urllib.parse.urlparse(a['url'])
tls = ssl.create_default_context()
tls.check_hostname = False
tls.verify_mode = ssl.CERT_NONE
with socket.create_connection((target.hostname, target.port or 443), timeout=10) as probe:
    source = probe.getsockname()[0]
request = urllib.request.Request(a['url'] + a['path'], data=json.dumps(a['body']).encode(), method='POST', headers=a['headers'])
try:
    status = urllib.request.urlopen(request, timeout=20, context=tls).status
except urllib.error.HTTPError as error:
    status = error.code
print(json.dumps({'source': source, 'status': status}))
"""


def edge_url(ctx: Ctx) -> str:
    """The edge as a container on the stack's networks reaches it: the public name, the port inside the edge."""
    return f'https://{urlparse(ctx.options.app_url).hostname}:{EDGE_INTERNAL_PORT}'


def container_sender(
    stack: Stack, service: str, url: str, path: str, body: Mapping[str, str], origin: str
) -> Callable[[Mapping[str, str]], tuple[str, int]]:
    def send(extra: Mapping[str, str]) -> tuple[str, int]:
        args = {
            'url': url, 'path': path, 'body': dict(body),
            'headers': {'Content-Type': 'application/json', 'Origin': origin, **extra},
        }  # fmt: skip
        answer: dict[str, Any] = json.loads(run_snippet(stack, service, SNIPPET, args))
        return str(answer['source']), int(answer['status'])

    return send


def host_sender(
    ctx: Ctx, address: str, path: str, body: Mapping[str, str]
) -> Callable[[Mapping[str, str]], tuple[str, int]]:
    """A client of the host bound to a local ``address`` (it works only where nothing rewrites the source)."""

    def send(extra: Mapping[str, str]) -> tuple[str, int]:
        o = ctx.options
        transport = httpx.HTTPTransport(local_address=address, verify=o.verify)
        reply = Client(o.app_url, origin=o.origin, transport=transport).send(
            'POST', path, json=dict(body), headers=dict(extra)
        )
        return address, reply.status

    return send
