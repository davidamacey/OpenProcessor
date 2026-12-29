"""What a refused call says: the engine's reason word, and whether and when to send it again.

A refusal carries ``google.rpc.ErrorInfo`` and, when it passes by itself, ``google.rpc.RetryInfo``
(https://grpc.io/docs/guides/error/); the domain and words are ``op_vision_proto::reason``. Read the
reason or the status code, never the message text. Takes the ``grpc.RpcError`` of either client.
Nothing is retried here.

A batch answer says the same per item: ``ItemStatus.reason`` and ``retry_delay``
(``TaskOutcome`` in ``Analyze``).
"""

from __future__ import annotations

from typing import Any, cast

import grpc
from google.protobuf.message import DecodeError
from google.rpc import error_details_pb2, status_pb2


#: ``ErrorInfo.domain`` of every refusal the engine makes.
ERROR_DOMAIN = 'vision.openprocessor'
#: The wait for a call the transport lost, which says none: the engine's own default hint.
NO_HINT_RETRY_SECONDS = 0.25

_DETAILS_KEY = 'grpc-status-details-bin'


def _detail(error: Any, message: Any) -> Any:
    """The first detail of ``message``'s type on ``error``, read into it; ``None`` without one."""
    for key, value in error.trailing_metadata() or ():
        if key != _DETAILS_KEY:
            continue
        try:
            details = status_pb2.Status.FromString(value).details
            return next((message for detail in details if detail.Unpack(message)), None)
        except DecodeError:
            return None
    return None


def reason_of(error: grpc.RpcError) -> str | None:
    """The engine's reason word (``QUEUE_FULL``, ``CREDENTIALS_REFUSED``, ...), or ``None`` when the
    refusal is not the engine's. A word this package does not know is possible: go by the code then."""
    info = _detail(error, error_details_pb2.ErrorInfo())
    if info is None or info.domain != ERROR_DOMAIN:
        return None
    return str(info.reason)


def retry_after(error: grpc.RpcError) -> float | None:
    """Seconds to wait at least before sending the call again; ``None``: do not send it again.

    The engine's hint where there is one. Without it a call is worth sending again only when the
    transport lost it: ``UNAVAILABLE``, or ``INTERNAL`` or ``UNKNOWN`` that carries no ``ErrorInfo``
    (the engine's own faults carry one). A person who waits gives up after a few attempts; bulk work
    may go on until its deadline.
    """
    hint = _detail(error, error_details_pb2.RetryInfo())
    if hint is not None:
        return float(hint.retry_delay.ToTimedelta().total_seconds())
    # Every error of a call is also a grpc.Call.
    code = cast('grpc.Call', error).code()
    lost = code == grpc.StatusCode.UNAVAILABLE or (
        code in {grpc.StatusCode.INTERNAL, grpc.StatusCode.UNKNOWN}
        and _detail(error, error_details_pb2.ErrorInfo()) is None
    )
    return NO_HINT_RETRY_SECONDS if lost else None
