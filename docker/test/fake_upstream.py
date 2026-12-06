"""A stand-in for a web UI behind the Cropwright gateway (docker/test/compose.gateway-upstreams.yml).

The gateway row of the chapter 13 gate asks whether the owner reaches /grafana/, /prometheus/ and /mlflow/
(200) while nobody else does. What that proves is the gateway's sign-in and admin check in front of an
upstream, so any upstream that answers 200 serves the bar; this one answers every GET with the name it was
started as and the path it received, so the row can also see which upstream the gateway chose and what
path it sent. It is not Grafana, Prometheus or MLflow: those are the `monitoring` and `training` profiles
of docker-compose.yml.

    FAKE_UPSTREAM_NAME=grafana FAKE_UPSTREAM_PORT=3000 python3 fake_upstream.py
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


NAME = os.environ.get('FAKE_UPSTREAM_NAME', 'upstream')
PORT = int(os.environ.get('FAKE_UPSTREAM_PORT', '8000'))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = json.dumps({'upstream': NAME, 'path': self.path}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # the base class logs to stderr; one line per request here
    def log_message(self, *args: object) -> None:
        print(f'fake-upstream {NAME} {str(args[0]) % args[1:]}')


if __name__ == '__main__':
    ThreadingHTTPServer(('0.0.0.0', PORT), Handler).serve_forever()  # nosec B104  the compose network only
