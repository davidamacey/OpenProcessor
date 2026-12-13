"""The H.264 sample walk the video burn-in needs, and nothing more (plan 15 section 4.11).

An MP4 sample of an ``avc1``/``avc3`` track is a run of NAL units, each behind a big-endian length of
``lengthSizeMinusOne + 1`` bytes (1, 2 or 4) named by the track's ``avcC`` record (ISO/IEC 14496-15 section 5.3.3.1).
The first byte of a NAL unit holds ``forbidden_zero_bit`` (always 0), ``nal_ref_idc`` and ``nal_unit_type`` (ITU-T
H.264 section 7.3.1; the types are table 7-1 of section 7.4.1.2): 1 to 5 are coded slices (5 is a slice of an IDR
picture, the only place a new coded video sequence and a new sequence parameter set start), 6 is SEI, 7 a sequence and
8 a picture parameter set.

The burn-in reads three things with this: whether a keyframe is an IDR (a legal cut), which parameter sets a sample
carries in band (they must equal the ``avcC`` sets), and the slices and SEI of a copied packet (they must reach the
joined file unchanged). Anything ffmpeg or ffprobe can answer is asked of them instead.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable

NAL_IDR: Final = 5
NAL_SEI: Final = 6
NAL_SPS: Final = 7
NAL_PPS: Final = 8
VCL_TYPES: Final = frozenset(range(1, 6))
"""The coded slice types (table 7-1): non-IDR, partitions A to C, IDR."""
PARAMETER_SET_TYPES: Final = frozenset({NAL_SPS, NAL_PPS})
LENGTH_SIZES: Final = frozenset({1, 2, 4})
_FORBIDDEN_BIT: Final = 0x80
_TYPE_MASK: Final = 0x1F


class MalformedSampleError(ValueError):
    """A sample or an ``avcC`` record that does not parse: the burn-in refuses the source rather than guess."""


@dataclass(frozen=True)
class AvcConfig:
    """What the burn-in reads of an ``avcC`` record (ISO/IEC 14496-15 5.3.3.1.2)."""

    profile_idc: int
    level_idc: int
    length_size: int
    sps: tuple[bytes, ...]
    pps: tuple[bytes, ...]

    @property
    def parameter_sets(self) -> frozenset[bytes]:
        return frozenset((*self.sps, *self.pps))


class _Reader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._at = 0

    def take(self, n: int) -> bytes:
        if self._at + n > len(self._data):
            raise MalformedSampleError('the avcC record ends short')
        out = self._data[self._at : self._at + n]
        self._at += n
        return out

    def byte(self) -> int:
        return self.take(1)[0]

    def sets(self, count: int) -> tuple[bytes, ...]:
        return tuple(self.take(int.from_bytes(self.take(2), 'big')) for _ in range(count))


def parse_avcc(record: bytes) -> AvcConfig:
    """The length size and the parameter sets of an ``AVCDecoderConfigurationRecord``.

    Raises:
        MalformedSampleError: the record is short, or its ``configurationVersion`` is not 1.
    """
    reader = _Reader(record)
    if reader.byte() != 1:
        raise MalformedSampleError('not an avcC record of configurationVersion 1')
    profile, _compat, level = reader.byte(), reader.byte(), reader.byte()
    length_size = (reader.byte() & 0x03) + 1
    sps = reader.sets(reader.byte() & 0x1F)
    pps = reader.sets(reader.byte())
    return AvcConfig(profile, level, length_size, sps, pps)


def nal_type(unit: bytes) -> int:
    """``nal_unit_type`` of a unit (the low five bits of its first byte)."""
    return unit[0] & _TYPE_MASK


def nal_units(sample: bytes, length_size: int) -> list[bytes]:
    """The NAL units of a length-prefixed sample, in order.

    Raises:
        MalformedSampleError: ``length_size`` is not 1, 2 or 4; a length runs past the sample or is cut short; a
            unit is empty or has ``forbidden_zero_bit`` set.
    """
    if length_size not in LENGTH_SIZES:
        raise MalformedSampleError(f'a NAL length size of {length_size} bytes')
    units: list[bytes] = []
    at = 0
    while at < len(sample):
        if at + length_size > len(sample):
            raise MalformedSampleError('a NAL length prefix is cut short')
        size = int.from_bytes(sample[at : at + length_size], 'big')
        at += length_size
        if size == 0 or at + size > len(sample):
            raise MalformedSampleError('a NAL length is zero or runs past the sample')
        unit = sample[at : at + size]
        if unit[0] & _FORBIDDEN_BIT:
            raise MalformedSampleError('a NAL unit has forbidden_zero_bit set')
        units.append(unit)
        at += size
    return units


def is_idr(units: Iterable[bytes]) -> bool:
    """Whether the sample holds a slice of an IDR picture."""
    return any(nal_type(u) == NAL_IDR for u in units)


def parameter_sets(units: Iterable[bytes]) -> list[bytes]:
    """The sequence and picture parameter sets among ``units``, in order."""
    return [u for u in units if nal_type(u) in PARAMETER_SET_TYPES]


def strip_parameter_sets(units: Iterable[bytes]) -> list[bytes]:
    """``units`` without their sequence and picture parameter sets."""
    return [u for u in units if nal_type(u) not in PARAMETER_SET_TYPES]


def compared_units(units: Iterable[bytes]) -> tuple[str, ...]:
    """The SHA-256 (hex) of each slice and SEI unit, in order: what a copied packet must keep byte for byte."""
    return tuple(
        hashlib.sha256(u).hexdigest()
        for u in units
        if nal_type(u) in VCL_TYPES or nal_type(u) == NAL_SEI
    )
