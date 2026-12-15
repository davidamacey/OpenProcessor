"""The decode-route vocabulary is closed and covers every status the frame engine can answer."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.domain.decode_route import CPU_REASONS, DECODE_ROUTES, PREP_STATUSES, check_route


ENGINE_SRC = Path(__file__).resolve().parents[1] / 'engine' / 'crates' / 'frame_engine' / 'src'
#: The files whose non-test code gives a photo a status instead of pixels.
STATUS_FILES = (
    'photo/mod.rs',
    'photo/calls.rs',
    'engine/gpu.rs',
    'host/mod.rs',
    'host/raw.rs',
    'photo/source.rs',
)


def _production(rel: str) -> str:
    """The file's text before its test module."""
    return (ENGINE_SRC / rel).read_text().split('#[cfg(test)]')[0]


def _route_reasons() -> tuple[set[str], set[str]]:
    """What ``route`` of ``jpeg_header.rs`` answers, by kind: the reasons of ``Decoder::Cpu`` (and
    what ``structural_reason`` returns) and the statuses of ``Decoder::Refused``."""
    text = _production('jpeg_header.rs')
    structural = text[text.index('fn structural_reason') : text.index('/// `route`')]
    cpu = set(re.findall(r'Some\("(\w+)"\)', structural)) | set(re.findall(r'Cpu\("(\w+)"\)', text))
    return cpu, set(re.findall(r'Refused\("(\w+)"\)', text))


def _container_reasons() -> set[str]:
    """The reasons ``photo/source.rs`` ``decide`` gives a photo the JPEG route did not: the host container
    names the route (``cpu_raw`` for a camera RAW)."""
    return set(re.findall(r'"cpu_(\w+)"\.to_owned\(\)', _production('photo/source.rs')))


def _engine_statuses() -> set[str]:
    """The literals the engine answers a photo with: ``Ok("..")``, ``Err("..")``, ``Status("..")``
    and ``refused(&plan, "..")`` in the files that decide a photo's outcome."""
    found: set[str] = set()
    for rel in STATUS_FILES:
        text = _production(rel)
        found |= set(re.findall(r'(?:Ok|Err|Status)\("(\w+)"\)', text))
        found |= set(re.findall(r'refused\(&plan, "(\w+)"\)', text))
        # a host refusal names its status (`status: "huge"`) and LibRaw's codes map to (status, reason)
        if rel.startswith('host/'):
            found |= set(re.findall(r'\bstatus: "(\w+)"', text))
            found |= set(
                re.findall(r'\("(\w+)", "(?:unsupported|corrupt|too_large|other)"\)', text)
            )
    return found


def test_every_status_the_engine_answers_is_a_known_status() -> None:
    engine = _engine_statuses()
    assert {'over_budget', 'gpu_memory', 'decoder', 'huge'} <= engine, engine
    _, refused = _route_reasons()
    answered = refused | engine
    assert answered, 'the scan found no statuses'
    assert answered <= set(PREP_STATUSES), answered - set(PREP_STATUSES)


def test_every_reason_the_engine_decodes_on_the_host_has_a_route() -> None:
    cpu, _ = _route_reasons()
    named_by_container = _container_reasons()
    assert named_by_container == {'raw'}, named_by_container
    assert cpu | named_by_container == set(CPU_REASONS), (cpu, CPU_REASONS)
    assert not cpu & named_by_container
    for reason in cpu | named_by_container:
        assert f'cpu_{reason}' in DECODE_ROUTES


def test_a_reason_the_engine_decodes_is_not_also_a_status_it_refuses_with() -> None:
    assert not set(CPU_REASONS) & set(PREP_STATUSES)


def test_a_camera_raw_has_its_own_host_route_after_the_jpeg_ones() -> None:
    assert 'cpu_raw' in DECODE_ROUTES
    assert check_route('cpu_raw') == 'cpu_raw'
    assert CPU_REASONS[-1] == 'raw'


def test_an_over_cap_photo_has_its_own_host_route() -> None:
    assert 'cpu_over_cap' in DECODE_ROUTES
    assert check_route('cpu_over_cap') == 'cpu_over_cap'


def test_the_names_are_unique_and_cpu_routes_are_prefixed() -> None:
    assert len(set(DECODE_ROUTES)) == len(DECODE_ROUTES)
    assert all(r == 'gpu' or r.startswith('cpu_') for r in DECODE_ROUTES)


@pytest.mark.parametrize('route', ['cpu_telepathy', 'cpu_corrupt', 'cpu_call_failed', ''])
def test_a_route_outside_the_vocabulary_is_rejected(route: str) -> None:
    with pytest.raises(ValueError, match='unknown decode route'):
        check_route(route)


def test_the_video_routes_are_their_own_closed_list_and_the_photo_list_is_unchanged() -> None:
    from src.domain.decode_route import VIDEO_DECODE_ROUTES

    assert VIDEO_DECODE_ROUTES == ('video_gpu', 'video_prepared')
    assert not set(VIDEO_DECODE_ROUTES) & set(DECODE_ROUTES)
    for route in VIDEO_DECODE_ROUTES:
        assert check_route(route) == route
