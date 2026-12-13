"""Where a face or a plate is, over the time of a video: the rules behind the redaction track (plan 15 sections 4.9, 4.11).

Pure. :func:`track_samples` turns what the analysis stored into **samples**: for each face track, its box on every
sampled frame (faces of one ``video_face_tracks`` number are one track; a face with no track is a track of its own),
and for each vehicle track, either the place of its plate inside the vehicle box on every sample (the plate the
best still's ``region`` box found, mapped onto each sample's vehicle box) or, where no plate place is known, the
whole vehicle box:

* a track whose best still holds a plate box is covered by that plate's place;
* a track whose best still was too small to look for a plate (the vehicle's long side under the search floor), and a
  track with no best still, is covered by its whole vehicle box (nothing says where its plate is);
* a track searched at full size that found no plate is not covered.

The samples are ungrown, exactly as stored. :func:`display_spans` builds what the owner's player draws from them
(each sample's box held until the next sampled frame, widened to hold a move to the next sample, grown by the
margin of its kind); :func:`boxes_at` gives the boxes on one sampled frame (a video tile's poster). The burn-in
(``video_burn.frame_boxes``) reads the same samples with its own interpolation and padding.

A box that lies wholly outside the frame once grown and clipped covers no pixel and is dropped.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.domain.region_boxes import expand_box


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from src.domain.privacy_display import Action

Box = tuple[float, float, float, float]
Kind = Literal['face', 'plate']
Style = Literal['blur', 'cover']

STYLE_OF_ACTION: Final[Mapping[str, Style | None]] = {'show': None, 'blur': 'blur', 'hide': 'cover'}
"""The style a stored action draws with: ``hide`` is served as ``cover``; ``show`` draws nothing."""

PHOTO_MARGIN: Final = 1.2
"""A box detected on the picture itself, grown by 10% of its size on each side (the margin of
:func:`~src.domain.region_boxes.expand_box`: 1 is the box, 1.2 is 10% more on each side)."""
FACE_MARGIN: Final = 1.5
"""A face between samples: 25% on each side."""
PLATE_MARGIN: Final = 2.0
"""A plate whose place was mapped from another frame: 50% on each side."""
VEHICLE_MARGIN: Final = 1.2
"""A whole vehicle box: 10% on each side (it is already large)."""
SAMPLE_TOLERANCE_S: Final = 1e-3
"""Two stored times (single precision) are the same sampled frame within this."""
SAMPLE_STRIDE: Final = 5
"""``sample_boxes`` holds ``t_s, x1, y1, x2, y2`` per sample."""


@dataclass(frozen=True)
class Sample:
    """A subject's box at one sampled time, ungrown."""

    t_s: float
    box: Box


@dataclass(frozen=True)
class TrackSamples:
    """One covered subject over time: a face track, a vehicle's plate or (``whole_vehicle``) a vehicle."""

    kind: Kind
    key: str
    samples: tuple[Sample, ...]
    whole_vehicle: bool = False

    @property
    def margin(self) -> float:
        """How far the box grows on each side (see the margin constants)."""
        if self.kind == 'face':
            return FACE_MARGIN
        return VEHICLE_MARGIN if self.whole_vehicle else PLATE_MARGIN


@dataclass(frozen=True)
class FaceBox:
    """A stored face on a sampled frame; ``track_no`` is its ``video_face_tracks`` number (``None`` before the
    tracks job ran)."""

    t_s: float
    box: Box
    face_key: int
    track_no: int | None


@dataclass(frozen=True)
class BestStill:
    """A vehicle track's best still: the vehicle's box on it and the plate boxes found inside it (all in the
    still's frame)."""

    vehicle_box: Box
    plate_boxes: tuple[Box, ...]


@dataclass(frozen=True)
class VehicleTrack:
    """A vehicle track as stored: its per-sample boxes (``None``: analysed before they were kept) and its best
    still (``None``: none was kept)."""

    track_no: int
    sample_boxes: tuple[float, ...] | None
    best: BestStill | None


@dataclass(frozen=True)
class Span:
    """A box held over ``[t0_s, t1_s)``, already grown."""

    kind: Kind
    style: Style
    t0_s: float
    t1_s: float
    box: Box


def grown(box: Box, margin: float) -> Box | None:
    """``box`` grown by ``margin`` and clipped to the frame; ``None`` when it then covers no pixel."""
    x1, y1, x2, y2 = expand_box(box, margin)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def union(a: Box, b: Box) -> Box:
    """The smallest box that holds both."""
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _chunks(flat: Sequence[float]) -> list[Sample]:
    return [
        Sample(
            float(flat[i]),
            (float(flat[i + 1]), float(flat[i + 2]), float(flat[i + 3]), float(flat[i + 4])),
        )
        for i in range(0, len(flat) - len(flat) % SAMPLE_STRIDE, SAMPLE_STRIDE)
    ]


def face_tracks(faces: Iterable[FaceBox]) -> list[TrackSamples]:
    """The faces of a video as tracks: one per track number, and one per face that has none."""
    grouped: dict[str, list[Sample]] = {}
    for face in faces:
        key = f'face:{face.face_key}' if face.track_no is None else f'face_track:{face.track_no}'
        grouped.setdefault(key, []).append(Sample(face.t_s, face.box))
    return [
        TrackSamples('face', key, tuple(sorted(samples, key=lambda s: s.t_s)))
        for key, samples in grouped.items()
    ]


def _place(vehicle: Box, plate: Box) -> Box | None:
    """The plate's place inside its vehicle as fractions of the vehicle box; ``None`` for a vehicle with no area."""
    width, height = vehicle[2] - vehicle[0], vehicle[3] - vehicle[1]
    if width <= 0 or height <= 0:
        return None
    return (
        min(1.0, max(0.0, (plate[0] - vehicle[0]) / width)),
        min(1.0, max(0.0, (plate[1] - vehicle[1]) / height)),
        min(1.0, max(0.0, (plate[2] - vehicle[0]) / width)),
        min(1.0, max(0.0, (plate[3] - vehicle[1]) / height)),
    )


def _mapped(vehicle: Box, place: Box) -> Box:
    width, height = vehicle[2] - vehicle[0], vehicle[3] - vehicle[1]
    return (
        vehicle[0] + place[0] * width,
        vehicle[1] + place[1] * height,
        vehicle[0] + place[2] * width,
        vehicle[1] + place[3] * height,
    )


def _long_side_px(box: Box, frame_px: tuple[int, int] | None) -> float | None:
    if frame_px is None:
        return None
    return max((box[2] - box[0]) * frame_px[0], (box[3] - box[1]) * frame_px[1])


def vehicle_tracks(
    tracks: Iterable[VehicleTrack], frame_px: tuple[int, int] | None, search_min_px: float
) -> list[TrackSamples]:
    """The vehicle tracks that are covered, as tracks of plate places or whole vehicles (see the module
    docstring). A track whose per-sample boxes were not kept has no samples to give: the caller calls the
    answer pending (:func:`has_no_samples`)."""
    out: list[TrackSamples] = []
    for track in tracks:
        if track.sample_boxes is None:
            continue
        samples = _chunks(track.sample_boxes)
        best = track.best
        places = (
            []
            if best is None
            else [p for p in (_place(best.vehicle_box, plate) for plate in best.plate_boxes) if p]
        )
        if places:
            for ordinal, place in enumerate(places):
                mapped = tuple(Sample(s.t_s, _mapped(s.box, place)) for s in samples)
                out.append(TrackSamples('plate', f'vehicle:{track.track_no}:{ordinal}', mapped))
            continue
        long_side = None if best is None else _long_side_px(best.vehicle_box, frame_px)
        searched_at_size = long_side is not None and long_side >= search_min_px
        if not searched_at_size:
            out.append(
                TrackSamples(
                    'plate', f'vehicle:{track.track_no}', tuple(samples), whole_vehicle=True
                )
            )
    return out


def has_no_samples(tracks: Iterable[VehicleTrack]) -> bool:
    """Whether a vehicle track's per-sample boxes are missing (the video was analysed before they were kept)."""
    return any(t.sample_boxes is None for t in tracks)


def track_samples(
    faces: Iterable[FaceBox],
    vehicles: Iterable[VehicleTrack],
    *,
    frame_px: tuple[int, int] | None,
    search_min_px: float,
) -> list[TrackSamples]:
    """Every covered subject of a video over its sampled times: its face tracks, then its vehicle tracks."""
    return [*face_tracks(faces), *vehicle_tracks(vehicles, frame_px, search_min_px)]


def _next_time(frame_times: Sequence[float], t_s: float, interval_s: float) -> float:
    after = bisect_right(frame_times, t_s + SAMPLE_TOLERANCE_S)
    return frame_times[after] if after < len(frame_times) else t_s + interval_s


def display_spans(
    tracks: Iterable[TrackSamples],
    frame_times: Sequence[float],
    interval_s: float,
    styles: Mapping[Kind, Style],
    *,
    from_s: float = 0.0,
    until_s: float | None = None,
) -> list[Span]:
    """The spans the player draws for the subjects in ``styles``, for the samples at ``from_s`` up to ``until_s``.

    A sample at ``t`` holds from ``t`` to the next sampled frame of the video (``t + interval_s`` after the last).
    When the track has a sample on that next frame the box is the union of the two, so a subject moving in a
    straight line between them stays inside; otherwise the box alone. Either is grown by the track's margin.
    ``frame_times`` is every sampled time of the video, in order, through the frame after the last sample asked for."""
    spans: list[Span] = []
    for track in tracks:
        style = styles.get(track.kind)
        if style is None:
            continue
        samples = track.samples
        for i, sample in enumerate(samples):
            if sample.t_s < from_s or (until_s is not None and sample.t_s >= until_s):
                continue
            end = _next_time(frame_times, sample.t_s, interval_s)
            box = sample.box
            following = next(
                (s for s in samples[i + 1 :] if abs(s.t_s - end) <= SAMPLE_TOLERANCE_S),
                None,
            )
            if following is not None:
                box = union(box, following.box)
            held = grown(box, track.margin)
            if held is not None:
                spans.append(Span(track.kind, style, sample.t_s, end, held))
    return spans


def boxes_at(
    tracks: Iterable[TrackSamples], t_s: float, styles: Mapping[Kind, Style]
) -> list[tuple[Kind, Style, Box]]:
    """The grown boxes of the subjects in ``styles`` on the sampled frame at ``t_s`` (a video tile's poster)."""
    out: list[tuple[Kind, Style, Box]] = []
    for track in tracks:
        style = styles.get(track.kind)
        if style is None:
            continue
        for sample in track.samples:
            if abs(sample.t_s - t_s) <= SAMPLE_TOLERANCE_S:
                held = grown(sample.box, track.margin)
                if held is not None:
                    out.append((track.kind, style, held))
    return out


def style_of(action: Action) -> Style | None:
    """The style an action draws with, ``None`` for ``show``.

    Raises:
        KeyError: ``action`` is not one of the three (the caller has a row that does not parse).
    """
    return STYLE_OF_ACTION[action]
