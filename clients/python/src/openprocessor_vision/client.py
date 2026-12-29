"""The channel to the engine: who is calling, in which queue class, how long, how large.

Every call carries ``authorization``, ``op-client`` and ``op-queue-class`` as gRPC metadata and has a
deadline (``proto/op/vision/v1beta1/vision.proto``; the keys and classes are
``op_vision_proto::metadata``). The metadata is added by interceptors
(https://grpc.io/docs/guides/interceptors/), not call credentials, which gRPC does not send on a
channel without TLS; so such a channel is opened only to this host or to a name with no dot.

The secret is read from its file for every call, so a rotated file (a Kubernetes secret volume swaps a
symlink) is used at once. It is kept nowhere and no exception or ``repr`` holds it.

Nothing is retried here: ``openprocessor_vision.errors`` says whether and when to.
"""

from __future__ import annotations

import ipaddress
import re
import stat
from collections import namedtuple
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, cast, get_args

import grpc

from openprocessor_vision._pb import vision_pb2_grpc


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from os import PathLike


QueueClass = Literal['live', 'interactive', 'bulk', 'backfill']

#: The largest message either side of a channel takes.
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
#: The deadline of a call that names none; pass ``timeout=`` to a call for another.
DEFAULT_DEADLINE_SECONDS = 30.0

_AUTHORIZATION_KEY = 'authorization'
_BEARER_PREFIX = 'Bearer '
_CLIENT_KEY = 'op-client'
_QUEUE_CLASS_KEY = 'op-queue-class'
_CLIENT_NAME = re.compile(r'[a-z0-9-]{1,64}')
_MAX_SECRET_FILE_BYTES = 4096
_ADDRESS = re.compile(
    r'(?:\[(?P<ipv6>[0-9A-Fa-f:.]+)\]|(?P<host>[A-Za-z0-9_.-]+)):(?P<port>[0-9]{1,5})'
)
# A name with no dot, a compose service or `localhost`. A number is an IPv4 address in another
# spelling ("134744072" is 8.8.8.8), so digits alone and 0x… are not names.
_DOTLESS_NAME = re.compile(r'(?!0[xX])(?![0-9]+\Z)[A-Za-z0-9_-]+')


class SecretFileError(Exception):
    """The secret file cannot be used. The message names the file, never what is in it."""


def _read_secret(path: Path) -> str:
    """The secret: the file's text without the whitespace around it, one line of printable ASCII."""
    why = None
    raw = b''
    try:
        # The kind first: opening a pipe would wait for a writer. Both calls follow symlinks.
        if not stat.S_ISREG(path.stat().st_mode):
            why = 'it is not a regular file'
        else:
            with path.open('rb') as handle:
                raw = handle.read(_MAX_SECRET_FILE_BYTES + 1)
    except OSError as error:
        why = error.strerror or type(error).__name__
    # No decode error to chain (it would hold the file's bytes): a foreign byte fails isascii.
    secret = raw.decode('ascii', errors='replace').strip()
    if why is None:
        if len(raw) > _MAX_SECRET_FILE_BYTES:
            why = 'it is too large'
        elif not secret:
            why = 'it is empty'
        elif not (secret.isascii() and secret.isprintable()):
            why = 'it is not one line of printable ASCII'
    if why is not None:
        raise SecretFileError(f'the secret file {path}: {why}')
    return secret


class _SignIn:
    """What goes on every call."""

    def __init__(self, client: str, secret_file: str | PathLike[str], queue_class: str) -> None:
        if not _CLIENT_NAME.fullmatch(client):
            raise ValueError(f'a client name is 1 to 64 of a-z, 0-9 and -, not {client!r}')
        if queue_class not in get_args(QueueClass):
            raise ValueError(
                f'a queue class is one of {", ".join(get_args(QueueClass))}, not {queue_class!r}'
            )
        self.client = client
        self.queue_class = queue_class
        self.secret_file = Path(secret_file)
        # A wrong path fails here, not at the first call.
        _read_secret(self.secret_file)

    def metadata(self, given: Iterable[tuple[str, str | bytes]] | None) -> list[tuple[str, Any]]:
        """``given`` of the caller with the three entries of the sign-in."""
        ours = {
            _AUTHORIZATION_KEY: _BEARER_PREFIX + _read_secret(self.secret_file),
            _CLIENT_KEY: self.client,
            _QUEUE_CLASS_KEY: self.queue_class,
        }
        return [*((k, v) for k, v in given or () if k not in ours), *ours.items()]


def _deadline(timeout: float | None) -> float:
    return DEFAULT_DEADLINE_SECONDS if timeout is None else timeout


class _CallDetails(
    namedtuple(
        '_CallDetails',
        ('method', 'timeout', 'metadata', 'credentials', 'wait_for_ready', 'compression'),
    ),
    grpc.ClientCallDetails,
):
    pass


class _SyncInterceptor(grpc.UnaryUnaryClientInterceptor, grpc.StreamStreamClientInterceptor):
    def __init__(self, sign_in: _SignIn) -> None:
        self._sign_in = sign_in

    def _signed(self, details: Any) -> _CallDetails:
        return _CallDetails(
            details.method,
            _deadline(details.timeout),
            self._sign_in.metadata(details.metadata),
            details.credentials,
            details.wait_for_ready,
            details.compression,
        )

    def intercept_unary_unary(
        self, continuation: Callable[..., Any], client_call_details: Any, request: Any
    ) -> Any:
        return continuation(self._signed(client_call_details), request)

    def intercept_stream_stream(
        self, continuation: Callable[..., Any], client_call_details: Any, request_iterator: Any
    ) -> Any:
        return continuation(self._signed(client_call_details), request_iterator)


def _signed_async(sign_in: _SignIn, details: Any) -> grpc.aio.ClientCallDetails:
    return grpc.aio.ClientCallDetails(
        details.method,
        _deadline(details.timeout),
        grpc.aio.Metadata(*sign_in.metadata(details.metadata)),
        details.credentials,
        details.wait_for_ready,
    )


# Two classes: an asyncio channel files an interceptor under the first kind it is, never under two.
class _AsyncUnaryInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
    def __init__(self, sign_in: _SignIn) -> None:
        self._sign_in = sign_in

    async def intercept_unary_unary(
        self, continuation: Callable[..., Any], client_call_details: Any, request: Any
    ) -> Any:
        return await continuation(_signed_async(self._sign_in, client_call_details), request)


class _AsyncStreamInterceptor(grpc.aio.StreamStreamClientInterceptor):
    def __init__(self, sign_in: _SignIn) -> None:
        self._sign_in = sign_in

    async def intercept_stream_stream(
        self, continuation: Callable[..., Any], client_call_details: Any, request_iterator: Any
    ) -> Any:
        details = _signed_async(self._sign_in, client_call_details)
        return await continuation(details, request_iterator)


def _is_local(host: str) -> bool:
    """This host, or a name with no dot, which a compose network resolves."""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return _DOTLESS_NAME.fullmatch(host) is not None


def _endpoint(
    address: str, ca_file: str | PathLike[str] | None
) -> tuple[str, grpc.ChannelCredentials | None, list[tuple[str, int]]]:
    """The channel's target, its TLS credentials (``None``: plain) and options."""
    match = _ADDRESS.fullmatch(address)
    if match is None or not 0 < int(match['port']) < 65536:
        raise ValueError(f'an address is HOST:PORT or [IPV6]:PORT, not {address!r}')
    options = [
        ('grpc.max_send_message_length', MAX_MESSAGE_BYTES),
        ('grpc.max_receive_message_length', MAX_MESSAGE_BYTES),
    ]
    # Named as DNS, so that a host called like a gRPC scheme (`unix:1`) is still a host.
    target = f'dns:///{address}'
    if ca_file is None:
        if not _is_local(match['ipv6'] or match['host']):
            raise ValueError(
                f'{address} is not this host or a name without a dot: the secret would cross a network '
                "in the clear. Pass ca_file (the engine's certificate) for TLS."
            )
        # gRPC honours http_proxy; a proxy would read a plain call, secret and all.
        return target, None, [*options, ('grpc.enable_http_proxy', 0)]
    pem = Path(ca_file).read_bytes()
    if not pem.strip():
        # grpc would fall back to its own roots
        raise ValueError(f'the certificate file {ca_file} is empty')
    return target, grpc.ssl_channel_credentials(root_certificates=pem), options


class VisionClient:
    """A signed-in channel to one engine. ``stub`` is the generated ``VisionServiceStub``.

    ``address`` is ``HOST:PORT``; ``client`` and the content of ``secret_file`` are this app's entry
    in the engine's clients file. ``queue_class`` is how urgent its calls are, and may not be above
    what that entry allows. ``ca_file`` turns TLS on and is what the engine's certificate is checked
    against; without it only this host or a name with no dot is accepted.

    Raises:
        ValueError: the address, the name or the class is not acceptable.
        SecretFileError: the secret file cannot be used (also raised by a call, if it breaks later).
    """

    def __init__(
        self,
        address: str,
        client: str,
        secret_file: str | PathLike[str],
        *,
        queue_class: QueueClass = 'bulk',
        ca_file: str | PathLike[str] | None = None,
    ) -> None:
        sign_in = _SignIn(client, secret_file, queue_class)
        target, credentials, options = _endpoint(address, ca_file)
        self._about = f'{address!r}, {client!r}, queue_class={queue_class!r}'
        self._channel = (
            grpc.insecure_channel(target, options=options)
            if credentials is None
            else grpc.secure_channel(target, credentials, options=options)
        )
        self.stub = vision_pb2_grpc.VisionServiceStub(
            grpc.intercept_channel(self._channel, _SyncInterceptor(sign_in))
        )

    def __repr__(self) -> str:
        return f'{type(self).__name__}({self._about})'

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class AsyncVisionClient:
    """:class:`VisionClient` for asyncio. Make it inside the event loop that uses it."""

    stub: vision_pb2_grpc.VisionServiceAsyncStub

    def __init__(
        self,
        address: str,
        client: str,
        secret_file: str | PathLike[str],
        *,
        queue_class: QueueClass = 'bulk',
        ca_file: str | PathLike[str] | None = None,
    ) -> None:
        sign_in = _SignIn(client, secret_file, queue_class)
        target, credentials, options = _endpoint(address, ca_file)
        self._about = f'{address!r}, {client!r}, queue_class={queue_class!r}'
        interceptors: Sequence[grpc.aio.ClientInterceptor] = [
            _AsyncUnaryInterceptor(sign_in),
            _AsyncStreamInterceptor(sign_in),
        ]
        self._channel = (
            grpc.aio.insecure_channel(target, options=options, interceptors=interceptors)
            if credentials is None
            else grpc.aio.secure_channel(
                target, credentials, options=options, interceptors=interceptors
            )
        )
        self.stub = cast(
            'vision_pb2_grpc.VisionServiceAsyncStub',
            vision_pb2_grpc.VisionServiceStub(self._channel),
        )

    def __repr__(self) -> str:
        return f'{type(self).__name__}({self._about})'

    async def close(self) -> None:
        await self._channel.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()
