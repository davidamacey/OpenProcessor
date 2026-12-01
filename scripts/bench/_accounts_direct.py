"""A request made from inside one API container, so a row can choose the process it reaches (lane EK13).

``docker compose exec --index N <service> python -c <snippet>`` runs the standard library's ``urllib`` against
the container's own port. The snippet can also poll one path until a status shows, which is how the sessions
row times a revocation across two processes without paying the cost of one ``exec`` per poll.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._accounts_http import Reply


if TYPE_CHECKING:
    from collections.abc import Mapping

    from scripts.bench._accounts_stack import Stack

SNIPPET = """
import json, sys, time, urllib.request, urllib.error
a = json.loads(sys.argv[1])
def once():
    data = json.dumps(a['body']).encode() if a.get('body') is not None else None
    req = urllib.request.Request('http://127.0.0.1:%d%s' % (a['port'], a['path']), data=data,
                                 method=a['method'], headers=a['headers'])
    try:
        r = urllib.request.urlopen(req, timeout=20)
        return r.status, r.read().decode(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), dict(e.headers)
end = time.time() + a.get('poll_seconds', 0)
while True:
    status, body, headers = once()
    if not a.get('poll_until') or status == a['poll_until'] or time.time() >= end:
        break
    time.sleep(a.get('interval', 0.05))
print(json.dumps({'status': status, 'body': body, 'headers': headers, 't': time.time()}))
"""


def direct(
    stack: Stack,
    service: str,
    index: int,
    port: int,
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: Any = None,
    *,
    poll_until: int | None = None,
    poll_seconds: float = 0.0,
) -> tuple[Reply, float]:
    """The answer of API process ``index`` and the wall-clock time the call ended (the host clock is shared)."""
    args = {
        'port': port, 'method': method, 'path': path, 'headers': dict(headers), 'body': body,
        'poll_until': poll_until, 'poll_seconds': poll_seconds,
    }  # fmt: skip
    answer = json.loads(run_snippet(stack, service, SNIPPET, args, index))
    return Reply(answer['status'], httpx.Headers(answer['headers']), answer['body']), float(
        answer['t']
    )


def run_snippet(
    stack: Stack, service: str, snippet: str, args: Mapping[str, Any], index: int = 1
) -> str:
    """The last line a snippet prints inside API container ``index`` (arguments are one JSON argv)."""
    out = stack.exec(service, 'python', '-c', snippet, json.dumps(dict(args)), index=index)
    return out.stdout.strip().splitlines()[-1]
