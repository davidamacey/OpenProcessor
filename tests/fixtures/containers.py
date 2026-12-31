"""Starting and removing the throwaway containers of the tests on a host whose Docker daemon is slow.

The Docker SDK gives up on an API call after 60 seconds by default (``timeout``,
https://docker-py.readthedocs.io/en/stable/client.html). A daemon under load answers later than that and still
finishes the call: in the release round of 22 Dec 2026 one start and one removal ended in ``ReadTimeout``, and
eleven removals in "tried to kill container, but did not receive an exit event" for containers that had exited a
moment later. No test was wrong; each error landed on the last test of a worker.
"""

from __future__ import annotations

import warnings
from typing import Any


DOCKER_CLIENT: dict[str, Any] = {'timeout': 180}
"""``docker_client_kw`` of every testcontainers object of this folder: the SDK client's options."""
_REMOVE_TRIES = 3


class ContainerNotRemovedWarning(UserWarning):
    """A throwaway container is still on the host; the tests that used it are not in doubt."""


def on_loopback(container: Any, port: int) -> Any:
    """Publish ``port`` of a testcontainers container on a free port of 127.0.0.1. ``with_exposed_ports`` alone publishes on
    every address of the host, and a test server's password is in this public repository. ``with_bind_ports`` takes no
    address, so the entry is written as the Docker SDK reads it
    (https://docker-py.readthedocs.io/en/stable/containers.html, ``ports``)."""
    container.ports[str(port)] = ('127.0.0.1', None)
    return container


def remove_container(container: Any) -> None:
    """Stop and remove a testcontainers container; a daemon that cannot do it is a warning, not a failed test.

    A removal the daemon did not finish is asked again: the kill of the first request has ended by then. What is
    left after the last try is the reaper's, which testcontainers starts beside every session for this
    (Ryuk, https://testcontainers-python.readthedocs.io/en/latest/core/README.html)."""
    from docker.errors import APIError, NotFound
    from requests.exceptions import RequestException

    failures: list[str] = []
    for _ in range(_REMOVE_TRIES):
        try:
            container.stop()
        except NotFound:
            return
        except (APIError, RequestException) as exc:
            failures.append(f'{type(exc).__name__}: {exc}')
        else:
            return
    warnings.warn(
        f'a test container was not removed after {_REMOVE_TRIES} tries: {failures[-1]}',
        ContainerNotRemovedWarning,
        stacklevel=2,
    )
