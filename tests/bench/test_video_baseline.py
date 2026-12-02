"""MS14: ffmpeg argument lists, the parse of ffmpeg's stats and bench lines, the load rule."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts.bench import video_baseline as vb
from src.domain.video_codec import VideoFacts


# What jellyfin-ffmpeg writes with `-benchmark`: `\r`-separated stats lines, then the bench lines.
STDERR = (
    'frame=  120 fps=0.0 q=-0.0 size=N/A time=00:00:04.00 bitrate=N/A speed=   0x    \r'
    'frame=  900 fps=610 q=-0.0 Lsize=N/A time=00:00:30.00 bitrate=N/A speed=20.4x    \n'
    'bench: utime=1.250s stime=0.310s rtime=1.470s\n'
    'bench: maxrss=212345kB\n'
)


def facts() -> VideoFacts:
    return VideoFacts(
        container='mp4', codec='avc1', codec_string='avc1.640028', audio_codec='mp4a.40.2',
        bit_depth=8, transfer=None, width=1920, height=1080, rotation_deg=None,
        frame_rate=30.0, size_bytes=1000, duration_s=30.0,
    )  # fmt: skip


def test_parse_ffmpeg_takes_the_last_stats_line_and_the_bench_wall_time() -> None:
    got = vb.parse_ffmpeg(STDERR)
    assert got == vb.FfmpegRun(frames=900, wall_s=1.47, speed=20.4)


def test_parse_ffmpeg_without_a_stats_line_is_refused() -> None:
    with pytest.raises(ValueError, match='frame='):
        vb.parse_ffmpeg('bench: rtime=1.0s\n')


def test_decode_argv_all_frames_and_key_frames_only() -> None:
    src = Path('/clips/a.mp4')
    full = vb.decode_argv('/opt/ffmpeg/ffmpeg', src, key_only=False)
    assert full == [
        '/opt/ffmpeg/ffmpeg', '-nostdin', '-hide_banner', '-benchmark',
        '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
        '-i', '/clips/a.mp4', '-f', 'null', '-',
    ]  # fmt: skip
    keys = vb.decode_argv('/opt/ffmpeg/ffmpeg', src, key_only=True)
    assert keys[keys.index('-skip_frame') :][:2] == ['-skip_frame', 'nokey']
    assert keys.index('-skip_frame') < keys.index('-i')  # a decoder option goes before its input


def test_transcode_argv_is_the_products_with_the_benchmark_flags() -> None:
    argv = vb.transcode_argv('/opt/ffmpeg/ffmpeg', facts(), Path('/clips/a.mp4'), Path('/out'))
    assert argv[:4] == ['/opt/ffmpeg/ffmpeg', '-nostdin', '-hide_banner', '-benchmark']
    assert '-protocol_whitelist' in argv
    assert 'h264_nvenc' in argv
    assert argv[argv.index('-hwaccel') + 1] == 'cuda'  # NVDEC on: the worker's proven path
    assert argv[-1] == '/out/ffmpeg.m3u8'


def test_load_above_24_voids_the_run() -> None:
    assert vb.load_void(23.9, 24.0) is False
    assert vb.load_void(10.0, 24.1) is True
    assert vb.load_void(24.5, 1.0) is True


def test_loadgen_argv_is_the_ingest_plan_at_32_in_flight() -> None:
    argv = vb.loadgen_argv(
        loadgen='/bin/op-fe-loadgen', url='127.0.0.1:4621', list_file=Path('/l/coco.txt'),
        plan_file=Path('/p/ingest_real.json'), stats_url='127.0.0.1:4620',
        gpu_bus_id='00000000:C1:00.0', out=Path('/o/row.jsonl'),
    )  # fmt: skip
    assert argv[:2] == ['/bin/op-fe-loadgen', 'engine']
    assert argv[argv.index('--in-flight') + 1] == '32'
    assert argv[argv.index('--plan-file') + 1] == '/p/ingest_real.json'
    assert argv[argv.index('--label') + 1] == 'ms14:ingest:coco_bench_2000:32'


def test_photo_rate_reads_the_last_row_and_refuses_failures() -> None:
    ok = '{"photos": 1000, "failed": 0, "photos_per_s": 51.5}\n'
    assert vb.photo_rate('{"photos": 1, "failed": 0, "photos_per_s": 1.0}\n' + ok) == 51.5
    with pytest.raises(ValueError, match='failed'):
        vb.photo_rate('{"photos": 10, "failed": 2, "photos_per_s": 5.0}\n')


def test_median_and_summary_skip_void_repetitions() -> None:
    reps = [
        {'result': 10.0, 'void': False},
        {'result': 99.0, 'void': True},
        {'result': 12.0, 'void': False},
        {'result': 11.0, 'void': False},
    ]
    assert vb.summary(reps) == {'median': 11.0, 'runs': 3, 'void': 1}
    assert vb.summary([{'result': 1.0, 'void': True}]) == {'median': None, 'runs': 0, 'void': 1}


def test_clip_spec_reads_class_and_path() -> None:
    assert vb.clip_spec('hevc10=/v/a.mov') == ('hevc10', Path('/v/a.mov'))
    with pytest.raises(ValueError, match='CLASS=PATH'):
        vb.clip_spec('/v/a.mov')


def test_transcode_facts_file_builds_video_facts(tmp_path: Path) -> None:
    f = tmp_path / 'facts.json'
    f.write_text(
        '[{"path": "/v/a.mp4", "container": "mp4", "codec": "avc1", "codec_string": "avc1.640028",'
        ' "audio_codec": null, "bit_depth": 8, "transfer": null, "width": 1920, "height": 1080,'
        ' "rotation_deg": null, "frame_rate": 30.0, "size_bytes": 5, "duration_s": 9.5}]'
    )
    [(path, got)] = vb.read_transcode_facts(f)
    assert path == Path('/v/a.mp4')
    assert got.codec == 'avc1'
    assert got.duration_s == 9.5


def test_ledger_line_names_rates_and_voids() -> None:
    report = {
        'date': '2026-12-02',
        'photo': {'ingest_photos_per_s': {'median': 51.0, 'runs': 3, 'void': 0}},
        'decode': {
            'h264': {
                '/v/a.mp4': {
                    'all': {'median': 600.0, 'runs': 3, 'void': 0},
                    'key': {'median': 900.0, 'runs': 2, 'void': 1},
                }
            }
        },
        'transcode': {'/v/a.mp4': {'median': 4.5, 'runs': 3, 'void': 0}},
    }
    line = vb.ledger_line(report)
    assert 'ingest plan 51.0 photos/s' in line
    assert 'h264 a.mp4 all 600.0 key 900.0 frames/s' in line
    assert 'transcode a.mp4 4.5x' in line
    assert '1 void' in line


def test_main_dry_run_prints_commands_and_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    facts_file = tmp_path / 'facts.json'
    facts_file.write_text(
        '[{"path": "/v/a.mp4", "container": "mp4", "codec": "avc1", "codec_string": "avc1.640028",'
        ' "audio_codec": null, "bit_depth": 8, "transfer": null, "width": 1920, "height": 1080,'
        ' "rotation_deg": null, "frame_rate": 30.0, "size_bytes": 5, "duration_s": 9.5}]'
    )
    code = vb.main(
        [
            '--dry-run', '--clip', 'h264=/v/a.mp4', '--transcode-facts', str(facts_file),
            '--out', str(tmp_path / 'r.json'), '--workdir', str(tmp_path / 'w'),
            '--list', '/l/coco.txt', '--plan-file', '/p/i.json', '--gpu-bus-id', 'X',
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    assert '-skip_frame nokey' in out
    assert 'op-fe-loadgen' in out
    assert 'h264_nvenc' in out
    assert not (tmp_path / 'r.json').exists()


def test_the_parallel_row_starts_two_decoders_per_card_pinned_to_that_card() -> None:
    runs = vb.parallel_decode_runs('/opt/ffmpeg/ffmpeg', Path('/clips/a.mp4'), 2)
    assert len(runs) == vb.NVDEC_ENGINES_PER_CARD == 2
    for env, argv in runs:
        assert env == {'CUDA_VISIBLE_DEVICES': '2'}
        assert argv == vb.decode_argv('/opt/ffmpeg/ffmpeg', Path('/clips/a.mp4'), key_only=False)


def test_the_parallel_row_refuses_gpu_1_and_zero_processes() -> None:
    with pytest.raises(ValueError, match='GPU 1'):
        vb.parallel_decode_runs('/opt/ffmpeg/ffmpeg', Path('/c/a.mp4'), 1)
    with pytest.raises(ValueError, match='at least one'):
        vb.parallel_decode_runs('/opt/ffmpeg/ffmpeg', Path('/c/a.mp4'), 0, processes=0)


def test_run_parallel_adds_the_frames_of_every_process_over_the_longest_wall_time(
    tmp_path: Path,
) -> None:
    script = tmp_path / 'fake_ffmpeg.py'
    script.write_text(
        'import os, sys\n'
        'rt = os.environ["RT"]\n'
        'sys.stderr.write("frame= 900 fps=1 speed=2.0x\\n")\n'
        'sys.stderr.write(f"bench: utime=1s stime=1s rtime={rt}s\\n")\n'
    )
    runs = [
        ({'RT': '1.0'}, [sys.executable, str(script)]),
        ({'RT': '3.0'}, [sys.executable, str(script)]),
    ]
    assert vb.run_parallel(runs, timeout_s=60.0) == pytest.approx(1800 / 3.0)


def test_run_parallel_raises_when_one_process_fails(tmp_path: Path) -> None:
    runs: list[tuple[dict[str, str], list[str]]] = [
        ({}, [sys.executable, '-c', 'import sys; sys.exit(3)'])
    ]
    with pytest.raises(RuntimeError, match='exited 3'):
        vb.run_parallel(runs, timeout_s=60.0)


def test_the_parallel_gpu_flag_refuses_gpu_1_and_the_dry_run_names_the_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    facts_file = tmp_path / 'f.json'
    facts_file.write_text('[]')
    common = [
        '--transcode-facts', str(facts_file), '--list', 'l', '--plan-file', 'p', '--gpu-bus-id', 'b',
        '--workdir', str(tmp_path), '--clip', 'h264=/clips/a.mp4',
    ]  # fmt: skip
    with pytest.raises(SystemExit, match='GPU 1'):
        vb.main([*common, '--parallel-gpu', '1', '--dry-run'])
    assert vb.main([*common, '--parallel-gpu', '0', '--parallel-gpu', '2', '--dry-run']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith('CUDA_VISIBLE_DEVICES=2 ') for line in lines) == 2
    assert sum(line.startswith('CUDA_VISIBLE_DEVICES=0 ') for line in lines) == 2
