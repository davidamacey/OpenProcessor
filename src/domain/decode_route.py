"""The closed vocabulary of decode routes: how one photo's pixels were decoded.

``gpu`` is the frame engine's nvJPEG decode (``engine/crates/frame_engine/``). Every other name starts with
``cpu_`` and says why the engine decoded the photo on a CPU, inside the engine
(``engine/crates/frame_engine/src/host/``), for an image nvJPEG does not take: the reason is one of
:data:`CPU_REASONS`, and the engine's answer carries ``cpu_<reason>`` as its ``decode_route``. Every
reason but ``raw`` comes from the JPEG header route (``engine/crates/frame_engine/src/jpeg_header.rs``
``route``); ``raw`` comes from the host container (``engine/crates/frame_engine/src/photo/source.rs``
``decide``): a camera RAW is never a JPEG, so its route names LibRaw's container instead of ``not_jpeg``. Python decodes no photo: one the engine cannot
answer fails (``engine_unavailable``, ``decode_failed``) and carries no route.

The Prometheus counter ``op_decode_route_total``, the images document's ``decode_route`` and the
run tallies all use these names; :func:`check_route` rejects a name outside the lists.
"""

from __future__ import annotations


GPU = 'gpu'

#: Why the engine decodes an image on the host: the ``reason`` of a ``cpu`` route in
#: ``engine/crates/frame_engine/src/jpeg_header.rs``, and ``raw`` from ``photo/source.rs`` ``decide``.
CPU_REASONS: tuple[str, ...] = (
    'not_jpeg',
    'precision',
    'components',
    'progressive',
    'truncated',
    'small',
    'over_cap',
    'raw',
)

#: What the engine answers instead of ``ok``: it decoded nothing.
PREP_STATUSES: tuple[str, ...] = (
    'corrupt',
    'huge',
    'over_budget',
    'gpu_memory',
    'decoder',
)

#: The statuses that say the bytes are no picture any decoder of the engine opens (not its load, not
#: a size limit).
UNREADABLE_PICTURE_STATUSES: frozenset[str] = frozenset({'corrupt', 'decoder'})

DECODE_ROUTES: tuple[str, ...] = (
    GPU,
    *(f'cpu_{reason}' for reason in CPU_REASONS),
)


#: How a video's frames were decoded (``engine/video_engine/``): ``video_gpu`` is NVDEC on the original,
#: ``video_prepared`` NVDEC on the progressive H.264 analysis copy made for a codec NVDEC lacks. A separate
#: closed list: the photo engine's answer and its contract only ever carry :data:`DECODE_ROUTES`.
VIDEO_GPU = 'video_gpu'
VIDEO_PREPARED = 'video_prepared'
VIDEO_DECODE_ROUTES: tuple[str, ...] = (VIDEO_GPU, VIDEO_PREPARED)


def check_route(route: str) -> str:
    """``route`` itself; raises ``ValueError`` for a name outside :data:`DECODE_ROUTES` and
    :data:`VIDEO_DECODE_ROUTES`."""
    if route not in DECODE_ROUTES and route not in VIDEO_DECODE_ROUTES:
        raise ValueError(
            f'unknown decode route {route!r}; the closed lists are {DECODE_ROUTES} '
            f'and {VIDEO_DECODE_ROUTES}'
        )
    return route
