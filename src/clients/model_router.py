"""Pick the Triton server for each call (research GPU S-15, S-23).

The servers come from the active serving profile (one server by default). A call goes to the
server with the fewest outstanding requests *in this process* among those whose
``serving_reports`` say the model is ready; the choice and the count happen with no ``await``
between them, so concurrent callers on one event loop spread evenly without a lock. Counts are
per process on purpose: each API worker balances its own calls, and the ``op_model_router_outstanding``
gauge sums them across workers (prometheus_client multiprocess mode,
https://prometheus.github.io/client_python/multiprocess/).

Failing closed is the rule: a profile with servers but no ready report for the model raises
``NoServerError``. Every call carries its whole input today, so no call depends on what an earlier
one left in a server's memory; the per-image pinning that a resident-frame image-prep model needs
(research GPU S-15) comes with that model and its caller.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from prometheus_client import Gauge


DEFAULT_SERVER = 'default'
"""The name of the single server a deployment with no active serving profile uses (``TRITON_URL``)."""

OUTSTANDING = Gauge(
    'op_model_router_outstanding',
    'Triton calls this process has in flight, by server.',
    ['server'],
    multiprocess_mode='livesum',
)


class NoServerError(RuntimeError):
    """No server reports the model ready (or the pinned server no longer does)."""


@dataclass(frozen=True)
class Route:
    server: str
    url: str


class ModelRouter:
    def __init__(self, servers: Mapping[str, str], *, profile_revision: int | None = None) -> None:
        if not servers:
            msg = 'a router needs at least one server'
            raise ValueError(msg)
        self._servers = dict(servers)
        # The serving-profile setting revision this router was built from (None: no profile).
        self.profile_revision = profile_revision
        self._rebuilding = False
        self._outstanding = dict.fromkeys(self._servers, 0)
        # None: no reports are consulted (the single default server, as before the router).
        self._ready: dict[str, frozenset[str]] | None = {}

    @classmethod
    def single(cls, url: str) -> ModelRouter:
        """The default install: one server, always eligible, exactly the behaviour before routing."""
        router = cls({DEFAULT_SERVER: url})
        router._ready = None
        return router

    def urls(self) -> list[str]:
        """The gRPC address of every server, in profile order."""
        return list(self._servers.values())

    @property
    def follows_reports(self) -> bool:
        """False for the single default server, which is always eligible and needs no reports."""
        return self._ready is not None

    def reports_ready(self, model: str) -> bool:
        """Whether some server of a serving profile reports ``model`` ready; False for the single
        default server, which consults no reports."""
        return self._ready is not None and any(model in models for models in self._ready.values())

    def update_ready(self, ready: Mapping[str, Iterable[str]]) -> None:
        """Replace the per-server ready models (from ``serving_reports``); unknown servers are ignored."""
        self._ready = {server: frozenset(ready.get(server, ())) for server in self._servers}

    def outstanding(self) -> dict[str, int]:
        return dict(self._outstanding)

    def _eligible(self, server: str, model: str) -> bool:
        return self._ready is None or model in self._ready.get(server, frozenset())

    @property
    def rebuilding(self) -> bool:
        return self._rebuilding

    def hold_for_rebuild(self) -> None:
        """Refuse every call until a new router replaces this one (the profile changed)."""
        self._rebuilding = True

    def _pick(self, model: str, *with_models: str) -> str:
        if self._rebuilding:
            msg = 'the serving profile changed and the router is being rebuilt'
            raise NoServerError(msg)
        needed = (model, *with_models)
        candidates = [s for s in self._servers if all(self._eligible(s, m) for m in needed)]
        if not candidates:
            msg = f'no server reports {" and ".join(map(repr, needed))} ready'
            raise NoServerError(msg)
        return min(candidates, key=lambda s: self._outstanding[s])

    def choose(self, model: str, *with_models: str) -> Route:
        """The server a call would go to, without counting it: for a synchronous client that runs
        on a worker thread (the counts belong to the event loop's callers). A call that uses several
        models (``with_models``) goes to a server that holds all of them."""
        server = self._pick(model, *with_models)
        return Route(server, self._servers[server])

    @contextmanager
    def route(self, model: str) -> Iterator[Route]:
        """Count one call against the chosen server for as long as the ``with`` body runs."""
        server = self._pick(model)
        self._outstanding[server] += 1
        OUTSTANDING.labels(server).set(self._outstanding[server])
        try:
            yield Route(server, self._servers[server])
        finally:
            self._outstanding[server] -= 1
            OUTSTANDING.labels(server).set(self._outstanding[server])
