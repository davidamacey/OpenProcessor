"""The length-prefixed H.264 sample walk of the burn-in (plan 15 section 4.11).

ISO/IEC 14496-15 section 5.3.3 (the ``avcC`` record and its ``lengthSizeMinusOne``; a sample is a run of NAL units,
each behind a big-endian length of that many bytes) and ITU-T H.264 sections 7.3.1 and 7.4.1.2 (the NAL unit header:
``forbidden_zero_bit``, ``nal_ref_idc``, ``nal_unit_type``; type 5 is an IDR slice, 6 SEI, 7 SPS, 8 PPS).
"""

from __future__ import annotations

import pytest

from src.domain import h264_nal


SPS = bytes([0x67, 0x64, 0x00, 0x1F, 0xAC, 0xD9])
PPS = bytes([0x68, 0xEB, 0xE3, 0xCB])
SEI = bytes([0x06, 0x05, 0x01, 0x80])
IDR = bytes([0x65, 0x88, 0x84, 0x00, 0x33])
SLICE = bytes([0x41, 0x9A, 0x22, 0x11])
AUD = bytes([0x09, 0xF0])


def _sample(*units: bytes, size: int = 4) -> bytes:
    return b''.join(len(u).to_bytes(size, 'big') + u for u in units)


def _avcc(length_size: int = 4) -> bytes:
    return (
        bytes([1, 0x64, 0x00, 0x1F, 0xFC | (length_size - 1), 0xE0 | 1])
        + len(SPS).to_bytes(2, 'big')
        + SPS
        + bytes([1])
        + len(PPS).to_bytes(2, 'big')
        + PPS
    )


@pytest.mark.parametrize('size', [1, 2, 4])
def test_the_walk_returns_every_unit_of_a_sample_for_each_length_size(size: int) -> None:
    sample = _sample(AUD, SPS, PPS, SEI, IDR, size=size)
    assert h264_nal.nal_units(sample, size) == [AUD, SPS, PPS, SEI, IDR]


def test_an_idr_is_found_by_its_nal_type_and_a_plain_slice_is_not() -> None:
    assert h264_nal.is_idr(h264_nal.nal_units(_sample(SPS, PPS, IDR), 4))
    assert not h264_nal.is_idr(h264_nal.nal_units(_sample(SEI, SLICE), 4))
    assert [h264_nal.nal_type(u) for u in (IDR, SEI, SPS, PPS, SLICE)] == [5, 6, 7, 8, 1]


@pytest.mark.parametrize(
    'sample',
    [
        _sample(IDR)[:-1],  # the length runs past the end of the sample
        _sample(IDR) + b'\x00\x00',  # a length prefix cut short at the end
        b'\x00\x00\x00\x00' + _sample(IDR),  # a unit of length zero has no header
        _sample(bytes([0x80 | 0x65, 0x88])),  # forbidden_zero_bit set
    ],
)
def test_a_malformed_length_or_header_is_refused(sample: bytes) -> None:
    with pytest.raises(h264_nal.MalformedSampleError):
        h264_nal.nal_units(sample, 4)


def test_a_length_size_that_is_not_one_two_or_four_is_refused() -> None:
    with pytest.raises(h264_nal.MalformedSampleError):
        h264_nal.nal_units(_sample(IDR), 3)


def test_parameter_sets_are_stripped_and_kept_apart() -> None:
    units = h264_nal.nal_units(_sample(AUD, SPS, PPS, SEI, IDR), 4)
    assert h264_nal.strip_parameter_sets(units) == [AUD, SEI, IDR]
    assert h264_nal.parameter_sets(units) == [SPS, PPS]


def test_the_compared_units_are_the_slices_and_the_sei_by_hash() -> None:
    import hashlib

    units = h264_nal.nal_units(_sample(AUD, SPS, PPS, SEI, IDR), 4)
    assert h264_nal.compared_units(units) == (
        hashlib.sha256(SEI).hexdigest(),
        hashlib.sha256(IDR).hexdigest(),
    )


def test_the_avcc_record_gives_the_length_size_and_the_parameter_sets() -> None:
    config = h264_nal.parse_avcc(_avcc(2))
    assert config.length_size == 2
    assert config.sps == (SPS,)
    assert config.pps == (PPS,)
    assert config.parameter_sets == frozenset({SPS, PPS})
    assert config.profile_idc == 0x64
    assert config.level_idc == 0x1F


@pytest.mark.parametrize(
    'record',
    [b'', bytes([0, 0x64, 0, 0x1F, 0xFF, 0xE1]), _avcc()[:-2], _avcc()[:9]],
)
def test_a_short_or_unknown_avcc_record_is_refused(record: bytes) -> None:
    with pytest.raises(h264_nal.MalformedSampleError):
        h264_nal.parse_avcc(record)
