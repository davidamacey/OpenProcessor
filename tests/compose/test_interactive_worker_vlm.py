"""The interactive worker runs the "What is this?" look-up, which asks a model on the Docker host or in this
stack, and the `vlm` service never logs the requests it is sent (a look-up request holds a picture).

Docs: https://docs.docker.com/reference/compose-file/services/#extra_hosts (`host-gateway` is the host's
address inside the container); vLLM logs a request only when started with `--enable-log-requests`.
"""

from __future__ import annotations

import json

from compose._helpers import _services


HOST_LINE = 'host.docker.internal:host-gateway'


def test_the_interactive_worker_reaches_a_model_run_on_the_docker_host() -> None:
    services = _services()
    assert HOST_LINE in services['interactive-worker']['extra_hosts']
    # the line the Python API (api-py) has: the same word for the host in both
    assert HOST_LINE in services['api-py']['extra_hosts']


def test_the_vlm_service_never_logs_requests() -> None:
    vlm = _services()['vlm']
    assert '--enable-log-requests' not in json.dumps(vlm)
