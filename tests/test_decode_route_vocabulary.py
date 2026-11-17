"""The decode-route vocabulary is closed and covers every status the frame engine can answer."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.domain.decode_route import (
    CPU_REASONS,
    DECODE_ROUTES,
    PREP_STATUSES,
    check_route,
    cpu_reason_route,
    prep_status_route,
)


ENGINE_SRC = Path(__file__).resolve().parents[1] / 'native' / 'frame_engine' / 'src'
#: The files whose non-test code gives a photo a status instead of pixels.
STATUS_FILES = ('photo/mod.rs', 'photo/calls.rs', 'engine/gpu.rs', 'host/mod.rs', 'photo/source.rs')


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


def _engine_statuses() -> set[str]:
    """The literals the engine answers a photo with: ``Ok("..")``, ``Err("..")``, ``Status("..")``
    and ``refused(&plan, "..")`` in the files that decide a photo's outcome."""
    found: set[str] = set()
    for rel in STATUS_FILES:
        text = _production(rel)
        found |= set(re.findall(r'(?:Ok|Err|Status)\("(\w+)"\)', text))
        found |= set(re.findall(r'refused\(&plan, "(\w+)"\)', text))
    return found


def test_every_status_the_engine_answers_has_a_route() -> None:
    engine = _engine_statuses()
    assert {'over_budget', 'gpu_memory', 'decoder', 'huge'} <= engine, engine
    _, refused = _route_reasons()
    answered = refused | engine
    assert answered, 'the scan found no statuses'
    assert answered <= set(PREP_STATUSES), answered - set(PREP_STATUSES)
    for status in answered:
        assert prep_status_route(status) in DECODE_ROUTES


def test_every_reason_the_engine_decodes_on_the_host_has_a_route() -> None:
    cpu, _ = _route_reasons()
    assert cpu == set(CPU_REASONS), (cpu, CPU_REASONS)
    for reason in cpu:
        assert cpu_reason_route(reason) == f'cpu_{reason}'
        assert cpu_reason_route(reason) in DECODE_ROUTES


def test_a_reason_the_engine_decodes_is_not_also_a_status_it_refuses_with() -> None:
    assert not set(CPU_REASONS) & set(PREP_STATUSES)


def test_the_names_are_unique_and_cpu_routes_are_prefixed() -> None:
    assert len(set(DECODE_ROUTES)) == len(DECODE_ROUTES)
    assert all(r == 'gpu' or r.startswith('cpu_') for r in DECODE_ROUTES)


@pytest.mark.parametrize('status', ['telepathy', 'ok', ''])
def test_a_status_outside_the_vocabulary_is_rejected(status: str) -> None:
    with pytest.raises(ValueError, match='unknown decode route'):
        prep_status_route(status)
    with pytest.raises(ValueError, match='unknown decode route'):
        check_route(f'cpu_{status}')


@pytest.mark.parametrize('reason', ['telepathy', 'ok', 'huge', 'decoder', ''])
def test_a_cpu_reason_outside_the_vocabulary_is_rejected(reason: str) -> None:
    with pytest.raises(ValueError, match='unknown decode route reason'):
        cpu_reason_route(reason)


def test_the_call_failure_word_is_in_the_vocabulary() -> None:
    assert prep_status_route('call_failed') == 'cpu_call_failed'
