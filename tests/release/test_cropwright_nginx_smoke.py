"""The Cropwright nginx smoke: its script runs every variant, and the shipped config obeys nginx's buffer rule.

The real proof (nginx -t on the built image) needs docker and runs in build_and_publish.sh. Offline:
- smoke_cropwright_nginx.sh against a fake docker: each variant runs, one rejected variant fails the
  script and is named;
- a check of frontend/nginx.conf against the proxy buffer rule that once made nginx refuse the config
  (nginx source ngx_http_proxy_module.c, merge of proxy_busy_buffers_size; docs:
  https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_busy_buffers_size).
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE = REPO_ROOT / 'scripts' / 'release' / 'smoke_cropwright_nginx.sh'
NGINX_CONF = REPO_ROOT / 'frontend' / 'nginx.conf'

FAKE_DOCKER = """#!/bin/bash
echo "$*" >> "$FAKE_DOCKER_LOG"
if [[ -n "${FAKE_DOCKER_REJECT:-}" && "$*" == *"$FAKE_DOCKER_REJECT"* ]]; then
  echo '[emerg] "proxy_busy_buffers_size" must be less than the size of all "proxy_buffers" minus one buffer' >&2
  exit 1
fi
"""


def _run_smoke(
    tmp_path: Path, reject: str = ''
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    fake = tmp_path / 'docker'
    fake.write_text(FAKE_DOCKER)
    fake.chmod(0o755)
    log = tmp_path / 'calls.log'
    env = {
        **os.environ,
        'DOCKER_BIN': str(fake),
        'FAKE_DOCKER_LOG': str(log),
        'FAKE_DOCKER_REJECT': reject,
    }
    proc = subprocess.run(
        ['bash', str(SMOKE), 'img:test'], env=env, capture_output=True, text=True, check=False
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return proc, calls


def test_every_variant_runs_the_entrypoint_then_nginx_t(tmp_path: Path) -> None:
    proc, calls = _run_smoke(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert len(calls) == 7
    for call in calls:
        assert '/docker-entrypoint.d/40-runtime-config.sh' in call
        assert 'nginx -t' in call
        assert call.rstrip().endswith('img:test -c ' + call.split('img:test -c ', 1)[1])
    joined = '\n'.join(calls)
    assert '/run/secrets/op_tls' in joined
    assert 'OP_TLS_HSTS=true' in joined
    assert 'OP_TRUSTED_PROXIES=' in joined
    assert 'BASIC_AUTH' not in joined
    assert 'OP_GATEWAY_SUBPATHS=true' in joined
    assert 'OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB=65536' in joined


def test_a_rejected_variant_fails_the_smoke_and_is_named(tmp_path: Path) -> None:
    proc, _ = _run_smoke(tmp_path, reject='OP_GATEWAY_SUBPATHS=true')
    assert proc.returncode == 1
    assert 'FAIL  gateway-subpaths' in proc.stderr
    assert 'FAIL  defaults' not in proc.stderr
    assert 'proxy_busy_buffers_size' in proc.stderr


def test_usage_error(tmp_path: Path) -> None:
    proc = subprocess.run(['bash', str(SMOKE)], capture_output=True, text=True, check=False)
    assert proc.returncode == 2


# ── nginx's proxy buffer rule, checked on the shipped config ─────────────────

_PAGE = 4096
_UNITS = {'k': 1024, 'm': 1024 * 1024, '': 1}


def _size(text: str) -> int:
    m = re.fullmatch(r'(\d+)([km]?)', text)
    assert m, text
    return int(m.group(1)) * _UNITS[m.group(2)]


def _blocks(conf: str) -> list[tuple[str, str]]:
    """(header, body) of each location block, with the server-level directives appended to the body."""
    server_level: list[str] = []
    out: list[tuple[str, str]] = []
    depth = 0
    start = 0
    header = ''
    for i, ch in enumerate(conf):
        if ch == '{':
            if depth == 1:
                header = conf[start:i].strip().splitlines()[-1].strip()
                start = i + 1
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 1 and header.startswith('location'):
                out.append((header, conf[start:i]))
                start = i + 1
            elif depth == 1:
                start = i + 1
        elif ch == ';' and depth == 1:
            server_level.append(conf[start : i + 1])
            start = i + 1
    return [(h, b + '\n' + '\n'.join(server_level)) for h, b in out]


def buffer_rule_violations(conf: str) -> list[str]:
    bad: list[str] = []
    for header, raw_body in _blocks(conf):
        body = re.sub(r'#.*', '', raw_body)
        if (
            'proxy_buffer_size' not in body
            and 'proxy_buffers' not in body
            and 'proxy_busy_buffers_size' not in body
        ):
            continue
        size_m = re.search(r'proxy_buffer_size\s+(\w+);', body)
        bufs_m = re.search(r'proxy_buffers\s+(\d+)\s+(\w+);', body)
        busy_m = re.search(r'proxy_busy_buffers_size\s+(\w+);', body)
        buffer_size = _size(size_m.group(1)) if size_m else _PAGE
        num, each = (int(bufs_m.group(1)), _size(bufs_m.group(2))) if bufs_m else (8, _PAGE)
        biggest = max(buffer_size, each)
        busy = _size(busy_m.group(1)) if busy_m else 2 * biggest
        if busy < biggest:
            bad.append(f'{header}: busy {busy} below the largest buffer {biggest}')
        if busy > (num - 1) * each:
            bad.append(
                f'{header}: busy {busy} above all proxy_buffers minus one ({(num - 1) * each})'
            )
    return bad


# What be5847b0f fixed: a 64k proxy_buffer_size alone, so the default busy size (128k) exceeds 7 * 4k.
_BROKEN = """
server {
    location /v {
        proxy_buffering off;
        proxy_buffer_size 64k;
    }
}
"""


def test_the_buffer_rule_flags_the_config_that_nginx_refused() -> None:
    assert len(buffer_rule_violations(_BROKEN)) == 1


def test_shipped_nginx_conf_obeys_the_buffer_rule() -> None:
    conf = NGINX_CONF.read_text()
    assert 'proxy_buffer_size 64k' in conf, 'the rule check would be vacuous'
    assert buffer_rule_violations(conf) == []


@pytest.mark.parametrize('line', ['proxy_buffers 4 64k;\n        proxy_busy_buffers_size 256k;'])
def test_the_rule_flags_a_busy_size_above_all_buffers_minus_one(line: str) -> None:
    conf = f'server {{\n location /v {{\n proxy_buffer_size 64k;\n {line}\n }}\n}}\n'
    assert len(buffer_rule_violations(conf)) == 1
