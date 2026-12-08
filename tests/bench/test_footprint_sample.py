"""The footprint sampler's pure parts: working set, docker sizes, cgroup mapping, valkey, queue waits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.bench.footprint import sample as fs


if TYPE_CHECKING:
    from pathlib import Path

CID = 'ab' * 32
OTHER = 'cd' * 32


def test_working_set_is_current_minus_inactive_file() -> None:
    stat = 'anon 100\nfile 900\ninactive_file 300\nactive_file 600\n'
    assert fs.working_set_bytes(1000, stat) == 700
    assert fs.working_set_bytes(100, 'inactive_file 300\n') == 0
    assert fs.working_set_bytes(500, 'anon 1\n') == 500


@pytest.mark.parametrize(
    ('text', 'want'),
    [
        ('0B', 0),
        ('512MiB', 512 * 1024**2),
        ('1.5GiB', int(1.5 * 1024**3)),
        ('80.2kB', 80200),
        ('3GB', 3 * 1000**3),
        ('12KiB', 12 * 1024),
    ],
)
def test_parse_size_reads_docker_units(text: str, want: int) -> None:
    assert fs.parse_size(text) == want


def test_parse_size_refuses_a_unit_it_does_not_know() -> None:
    with pytest.raises(ValueError, match='not a docker size'):
        fs.parse_size('12 parsecs')


def test_parse_docker_stats_keeps_only_asked_names_and_skips_bad_lines() -> None:
    text = (
        '{"Name":"p-api-1","MemUsage":"230MiB / 31GiB"}\n'
        'not json\n'
        '{"Name":"p-db-1","MemUsage":"1GiB / 31GiB"}\n'
        '{"Name":"other-x-1","MemUsage":"9GiB / 31GiB"}\n'
    )
    assert fs.parse_docker_stats(text, ['p-api-1', 'p-db-1']) == {
        'p-api-1': 230 * 1024**2,
        'p-db-1': 1024**3,
    }


def test_read_working_set_tries_systemd_then_cgroupfs_and_none_when_absent(tmp_path: Path) -> None:
    systemd = tmp_path / 'system.slice' / f'docker-{CID}.scope'
    systemd.mkdir(parents=True)
    (systemd / 'memory.current').write_text('1000\n')
    (systemd / 'memory.stat').write_text('inactive_file 400\n')
    plain = tmp_path / 'docker' / OTHER
    plain.mkdir(parents=True)
    (plain / 'memory.current').write_text('50\n')
    (plain / 'memory.stat').write_text('inactive_file 0\n')
    assert fs.read_working_set(CID, tmp_path) == 600
    assert fs.read_working_set(OTHER, tmp_path) == 50
    assert fs.read_working_set('ef' * 32, tmp_path) is None


def test_container_id_from_cgroup_reads_both_drivers_and_none_outside_a_container() -> None:
    assert fs.container_id_from_cgroup(f'0::/system.slice/docker-{CID}.scope\n') == CID
    assert fs.container_id_from_cgroup(f'0::/docker/{CID}\n') == CID
    assert fs.container_id_from_cgroup('0::/user.slice/user-1000.slice/session-3.scope\n') is None


def test_vram_by_container_sums_per_container_and_drops_foreign_processes() -> None:
    texts = {
        10: f'0::/system.slice/docker-{CID}.scope\n',
        11: f'0::/system.slice/docker-{CID}.scope\n',
        12: f'0::/system.slice/docker-{OTHER}.scope\n',
        13: '0::/user.slice\n',
    }
    procs = [{'pid': p, 'mib': m} for p, m in ((10, 1000), (11, 500), (12, 7000), (13, 90))]
    assert fs.vram_by_container(procs, {CID: 'p-triton-1'}, lambda pid: texts[pid]) == {
        'p-triton-1': 1500
    }


def test_parse_valkey_reads_memory_and_the_queue_length() -> None:
    text = (
        '# Memory\r\nused_memory:1048576\r\nused_memory_human:1.00M\r\nmaxmemory:134217728\r\n3\r\n'
    )
    assert fs.parse_valkey(text) == {
        'valkey_used_memory': 1048576,
        'valkey_maxmemory': 134217728,
        'periodic_queue_len': 3,
    }


def test_periodic_waits_are_the_runs_of_non_empty_looks() -> None:
    assert fs.periodic_waits([0, 1, 1, 0, 0, 1, 0, 2, 3, 1], 2.0) == [4.0, 2.0, 6.0]
    assert fs.periodic_waits([0, 0], 1.0) == []


def test_io_stall_fields_read_cumulative_seconds_from_the_pressure_file(tmp_path: Path) -> None:
    f = tmp_path / 'io'
    f.write_text(
        'some avg10=1.00 avg60=0.50 avg300=0.10 total=2500000\n'
        'full avg10=0.00 avg60=0.00 avg300=0.00 total=500000\n'
    )
    assert fs.io_stall_fields(f) == {'io_some_stall_s': 2.5, 'io_full_stall_s': 0.5}
