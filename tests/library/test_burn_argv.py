"""The ffmpeg and ffprobe argument lists of the video burn-in (plan 15 section 4.11).

Inputs are built only by ``ffmpeg.input_args`` (the mov demuxer, the file protocol) and ``ffmpeg.concat_input_args``
(the concat demuxer over a list the job wrote, naming only the job's own part files); no metadata, chapter or data
stream reaches the copy; NVENC arguments come only from ``gpu_media.burn_args``. The ``sendcmd`` schedule that moves
the blur and the cover is evaluated here at every frame and must cover what ``video_burn.frame_boxes`` asks for.

Docs: FFmpeg 8.1 ffmpeg-formats ("concat": ``safe``), ffmpeg ("Stream copy", ``-map_metadata``, ``-fps_mode``),
ffmpeg-filters (``crop``, ``gblur``, ``overlay``, ``drawbox``, ``sendcmd``, "Timeline editing"), ffmpeg-codecs
("NVENC"), ffprobe (``-show_packets``, ``-show_data_hash``).
"""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from pathlib import Path

import pytest

from src.domain.redaction import PixelRect
from src.domain.redaction_track import Sample, TrackSamples
from src.domain.video_burn import StreamFacts, TrackRect, frame_boxes
from src.domain.video_codec import VideoFacts
from src.services.library.video import ffmpeg, gpu_media
from src.services.privacy.video_burn import run


SRC = Path('/library/a.mp4')
VIDEO = VideoFacts(
    container='mp4', codec='avc1', codec_string='avc1.4d0028', audio_codec='mp4a.40.2', bit_depth=8,
    transfer='sdr', width=1920, height=1080, rotation_deg=0, frame_rate=30.0, size_bytes=1, duration_s=10.0,
)  # fmt: skip
STREAM = StreamFacts(
    codec='h264', tag='avc1', profile='Main', level=40, pix_fmt='yuv420p', field_order='progressive',
    width=1920, height=1080, time_base=Fraction(1, 15360), has_b_frames=0, rotation=0, nvdec=True, config=None,
)  # fmt: skip


def _inputs(argv: list[str]) -> list[int]:
    return [i for i, a in enumerate(argv) if a == '-i']


def _no_metadata(argv: list[str]) -> None:
    assert argv[argv.index('-map_metadata') + 1] == '-1'
    assert argv[argv.index('-map_chapters') + 1] == '-1'
    assert '-dn' in argv
    assert '-sn' in argv


# --- the inputs ------------------------------------------------------------------------------------------------


def test_the_probes_read_the_input_through_the_hardened_builder() -> None:
    for argv in (ffmpeg.probe_stream_args('mp4', SRC), ffmpeg.probe_packet_args('mp4', SRC)):
        assert argv[-6:] == ffmpeg.input_args('mp4', SRC)
        assert '-show_data_hash' not in argv or argv[argv.index('-show_data_hash') + 1] == 'sha256'
    assert ffmpeg.FFPROBE.endswith('/ffprobe')


def _list(scratch: Path, text: str) -> Path:
    path = scratch / 'parts.txt'
    path.write_text(text, encoding='utf-8')
    return path


def test_the_concat_input_names_only_part_files_of_the_scratch_folder(tmp_path: Path) -> None:
    for name in ('part_00000.mp4', 'part_00001.mp4'):
        (tmp_path / name).write_bytes(b'x')
    path = _list(tmp_path, run.concat_list(['part_00000.mp4', 'part_00001.mp4']))
    assert ffmpeg.concat_input_args(path, tmp_path) == [
        '-f', 'concat', '-safe', '1', '-protocol_whitelist', 'file', '-i', str(path),
    ]  # fmt: skip


@pytest.mark.parametrize(
    'text',
    [
        "file '/library/a.mp4'\n",
        "file '../other/part_00000.mp4'\n",
        "file 'part_00000.mp4'\nfile 'http://example.com/x.mp4'\n",
        "ffconcat version 1.0\nfile 'part_00000.mp4'\n",
        "file 'part_00000.mp4'\ninpoint 2\n",
        "file 'missing.mp4'\n",
    ],
)
def test_a_list_naming_anything_but_a_part_in_the_scratch_folder_is_refused(
    tmp_path: Path, text: str
) -> None:
    (tmp_path / 'part_00000.mp4').write_bytes(b'x')
    with pytest.raises(ffmpeg.InputRefusedError):
        ffmpeg.concat_input_args(_list(tmp_path, text), tmp_path)


def test_a_list_outside_the_scratch_folder_is_refused(tmp_path: Path) -> None:
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    (scratch / 'part_00000.mp4').write_bytes(b'x')
    path = tmp_path / 'parts.txt'
    path.write_text("file 'scratch/part_00000.mp4'\n", encoding='utf-8')
    with pytest.raises(ffmpeg.InputRefusedError):
        ffmpeg.concat_input_args(path, scratch)


def test_a_part_name_outside_the_safe_set_is_not_written() -> None:
    with pytest.raises(ValueError, match='part'):
        run.concat_list(['../a.mp4'])


# --- the argument lists ------------------------------------------------------------------------------------------


def _every_input_is_built(argv: list[str]) -> None:
    for i in _inputs(argv):
        prefix = (
            argv[i - 6 : i] if argv[i - 6] == '-f' and argv[i - 5] == 'concat' else argv[i - 4 : i]
        )
        assert prefix in (
            ['-protocol_whitelist', 'file', '-f', 'mov'],
            ['-f', 'concat', '-safe', '1', '-protocol_whitelist', 'file'],
        ), argv


def test_the_split_copies_the_video_stream_at_the_cut_times(tmp_path: Path) -> None:
    argv = run.split_argv('mp4', SRC, [1.983, 3.983], tmp_path / 'part_%05d.mp4')
    _every_input_is_built(argv)
    assert argv[argv.index('-c') + 1] == 'copy'
    assert argv[argv.index('-bsf:v') + 1] == 'h264_mp4toannexb'
    assert ['-f', 'segment'] in [argv[i : i + 2] for i in range(len(argv))]
    assert argv[argv.index('-segment_times') + 1] == '1.983000,3.983000'
    assert argv[argv.index('-tag:v') + 1] == 'avc3'
    assert '-reset_timestamps' in argv
    _no_metadata(argv)


def test_a_burned_part_seeks_to_its_keyframe_and_encodes_with_the_shared_arguments(
    tmp_path: Path,
) -> None:
    decode = gpu_media.plan_decode(VIDEO, True, frames='system')
    argv = run.burn_argv(
        VIDEO, STREAM, SRC, decode, start_s=2.0000004, frames=60, graph='[0:v]null[v]',
        out=tmp_path / 'b.mp4',
    )  # fmt: skip
    _every_input_is_built(argv)
    assert argv[argv.index('-ss') + 1] == '2.000000'
    assert argv.index('-ss') < _inputs(argv)[0]
    assert argv[argv.index('-frames:v') + 1] == '60'
    encoder = gpu_media.burn_args(profile='Main', level=40, b_frames=0, frames=60)
    at = argv.index('-c:v')
    assert argv[at : at + len(encoder)] == encoder
    assert argv[argv.index('-fps_mode') + 1] == 'passthrough'
    assert argv[argv.index('-video_track_timescale') + 1] == '15360'
    assert argv[argv.index('-tag:v') + 1] == 'avc3'
    _no_metadata(argv)
    assert '-an' in argv


def test_the_join_maps_the_parts_and_the_source_s_audio_and_no_metadata(tmp_path: Path) -> None:
    (tmp_path / 'part_00000.mp4').write_bytes(b'x')
    listing = _list(tmp_path, run.concat_list(['part_00000.mp4']))
    argv = run.join_argv(
        VIDEO, STREAM, SRC, listing, tmp_path, audio_copy=True, out=tmp_path / 'o.mp4'
    )
    _every_input_is_built(argv)
    assert len(_inputs(argv)) == 2
    assert argv[argv.index('-map') + 1] == '0:v:0'
    assert '1:a:0?' in argv
    assert argv[argv.index('-c:v') + 1] == 'copy'
    assert argv[argv.index('-c:a') + 1] == 'copy'
    assert argv[argv.index('-tag:v') + 1] == 'avc3'
    assert argv[argv.index('-movflags') + 1] == '+faststart'
    _no_metadata(argv)


def test_audio_a_browser_cannot_play_is_encoded_once(tmp_path: Path) -> None:
    (tmp_path / 'part_00000.mp4').write_bytes(b'x')
    listing = _list(tmp_path, run.concat_list(['part_00000.mp4']))
    argv = run.join_argv(
        VIDEO, STREAM, SRC, listing, tmp_path, audio_copy=False, out=tmp_path / 'o.mp4'
    )
    assert argv[argv.index('-c:a') + 1] == 'aac'
    assert run.audio_copied(VIDEO)
    assert not run.audio_copied(dataclasses.replace(VIDEO, audio_codec='alac'))


def test_the_full_path_and_the_copy_carry_no_metadata(tmp_path: Path) -> None:
    decode = gpu_media.plan_decode(VIDEO, True, frames='system')
    full = run.full_argv(
        VIDEO, SRC, decode, '[0:v]null[v]', audio_copy=True, out=tmp_path / 'f.mp4'
    )
    _every_input_is_built(full)
    encoder = gpu_media.burn_args(profile=None, level=None, b_frames=0, frames=None)
    at = full.index('-c:v')
    assert full[at : at + len(encoder)] == encoder
    _no_metadata(full)
    copy = run.copy_argv(VIDEO, SRC, audio_copy=True, out=tmp_path / 'c.mp4')
    _every_input_is_built(copy)
    assert copy[copy.index('-c:v') + 1] == 'copy'
    _no_metadata(copy)


@pytest.mark.parametrize(
    ('profile', 'level', 'b_frames', 'want'),
    [
        ('Constrained Baseline', 31, 0, ['-profile:v', 'baseline', '-level', '3.1', '-coder', 'cavlc', '-bf', '0']),
        ('Main', 40, 0, ['-profile:v', 'main', '-level', '4.0', '-coder', 'cabac', '-bf', '0']),
        ('High', 42, 2, ['-profile:v', 'high', '-level', '4.2', '-coder', 'cabac', '-bf', '2', '-b_ref_mode', 'disabled']),
    ],
)  # fmt: skip
def test_a_burned_part_takes_the_source_s_profile_level_entropy_and_b_frames(
    profile: str, level: int, b_frames: int, want: list[str]
) -> None:
    args = gpu_media.burn_args(profile=profile, level=level, b_frames=b_frames, frames=90)
    at = args.index('-profile:v')
    assert args[at : at + len(want)] == want
    for pair in (['-g', '90'], ['-forced-idr', '1'], ['-no-scenecut', '1'], ['-cq', '19']):
        assert args[args.index(pair[0]) + 1] == pair[1]
    assert args[args.index('-c:v') + 1] == 'h264_nvenc'


def test_a_profile_nvenc_cannot_match_is_refused() -> None:
    with pytest.raises(ValueError, match='High 10'):
        gpu_media.burn_args(profile='High 10', level=40, b_frames=0, frames=30)


# --- the schedule ------------------------------------------------------------------------------------------------


def _state_at(schedule: run.Schedule, t: float) -> dict[str, dict[str, str]]:
    state: dict[str, dict[str, str]] = {}
    for slot in schedule.slots:
        state[slot.crop] = {'x': '0', 'y': '0'}
        state[slot.place] = {'x': '0', 'y': '0', 'w': '2', 'h': '2', 'enable': '0'}
    for command in schedule.commands:
        if command.t <= t:
            state[command.target][command.param] = command.value
    return state


def _drawn(schedule: run.Schedule, t: float) -> list[tuple[str, int, int, int, int]]:
    state = _state_at(schedule, t)
    out = []
    for slot in schedule.slots:
        place = state[slot.place]
        if place['enable'] != '1':
            continue
        if slot.style == 'blur':
            crop = state[slot.crop]
            assert (crop['x'], crop['y']) == (place['x'], place['y'])
            x, y = int(place['x']), int(place['y'])
            out.append(('blur', x, y, x + slot.w, y + slot.h))
        else:
            x, y = int(place['x']), int(place['y'])
            out.append(('cover', x, y, x + int(place['w']), y + int(place['h'])))
    return out


def test_the_schedule_covers_every_frame_box_at_every_frame_time() -> None:
    w, h = 1280, 720
    face = TrackSamples(
        'face', 'face_track:1',
        (Sample(0.0, (0.05, 0.10, 0.15, 0.30)), Sample(1.0, (0.70, 0.55, 0.85, 0.80)),
         Sample(2.0, (0.80, 0.60, 0.99, 0.99))),
    )  # fmt: skip
    plate = TrackSamples(
        'plate',
        'vehicle:2:0',
        (Sample(0.5, (0.40, 0.40, 0.45, 0.42)), Sample(1.5, (0.10, 0.80, 0.16, 0.83))),
    )
    times = [i / 30 for i in range(75)]
    boxes = frame_boxes([face, plate], {'face': 'blur', 'plate': 'cover'}, 1.0, times, w, h)
    schedule = run.schedule(boxes, times, w, h)
    assert {s.style for s in schedule.slots} == {'blur', 'cover'}
    for index, t in enumerate(times):
        drawn = _drawn(schedule, t)
        for want in boxes.get(index, []):
            r = want.rect
            assert any(
                d[0] == r.style and d[1] <= r.x1 and d[2] <= r.y1 and d[3] >= r.x2 and d[4] >= r.y2
                for d in drawn
            ), (t, r, drawn)
        assert len(drawn) == len(boxes.get(index, [])), t


def test_a_slot_is_switched_off_when_its_track_leaves() -> None:
    boxes = {0: [TrackRect('face:1', PixelRect('cover', 10, 10, 50, 50))]}
    schedule = run.schedule(boxes, [0.0, 0.04, 0.08], 640, 480)
    assert _drawn(schedule, 0.0) == [('cover', 10, 10, 50, 50)]
    assert _drawn(schedule, 0.04) == []


def test_the_graph_names_every_slot_and_reads_the_commands_file(tmp_path: Path) -> None:
    boxes = {
        0: [
            TrackRect('face:1', PixelRect('blur', 10, 10, 50, 50)),
            TrackRect('vehicle:3', PixelRect('cover', 100, 100, 150, 140)),
        ]
    }
    schedule = run.schedule(boxes, [0.0], 640, 480)
    graph = run.filter_graph(schedule, tmp_path / 'cmds.txt', head='format=yuv420p')
    assert graph.startswith(f"[0:v]format=yuv420p,sendcmd=f='{tmp_path / 'cmds.txt'}'")
    for slot in schedule.slots:
        assert f'{slot.place}=' in graph
    assert 'gblur=sigma=' in graph
    assert 't=fill' in graph
    assert graph.endswith('[v]')
    text = run.sendcmd_text(schedule)
    assert text.strip().endswith(';')
    with pytest.raises(ValueError, match='commands file'):
        run.filter_graph(schedule, Path("/tmp/it's.txt"), head='null')


# --- reading ffprobe's answers -------------------------------------------------------------------------------------

#: What ffprobe 8 printed for a two-second libx264 test clip (``-show_data``, ``-of json=c=1``).
EXTRADATA = (
    '\n00000000: 014d 400d ffe1 0018 674d 400d eca0 a0fd  .M@.....gM@.....\n'
    '00000010: 8088 0000 0300 0800 0003 01e0 78a1 4cb0  ............x.L.\n'
    '00000020: 0100 0468 ce0f c8                        ...h...\n'
)
STREAMS = {
    'streams': [
        {'index': 0, 'codec_name': 'h264', 'profile': 'Main', 'level': 13, 'codec_type': 'video',
         'codec_tag_string': 'avc1', 'width': 320, 'height': 240, 'has_b_frames': 2, 'pix_fmt': 'yuv420p',
         'field_order': 'progressive', 'time_base': '1/15360', 'extradata': EXTRADATA,
         'side_data_list': [{'side_data_type': 'Display Matrix', 'rotation': -90}]},
        {'index': 1, 'codec_name': 'aac', 'codec_type': 'audio', 'time_base': '1/48000'},
    ],
    'format': {'start_time': '0.021333'},
}  # fmt: skip


def test_the_stream_answer_gives_the_facts_and_the_avcc() -> None:
    from src.services.privacy.video_burn import probe

    found = probe.parse_streams(STREAMS, nvdec=True)
    facts = found.facts
    assert (facts.codec, facts.tag, facts.profile, facts.level) == ('h264', 'avc1', 'Main', 13)
    assert facts.time_base == Fraction(1, 15360)
    assert facts.rotation == 90
    assert facts.config is not None
    assert facts.config.length_size == 4
    assert facts.config.sps[0][:4] == bytes.fromhex('674d400d')
    assert facts.config.pps == (bytes.fromhex('68ce0fc8'),)
    assert (found.video_index, found.audio_index, found.audio_tb) == (0, 1, Fraction(1, 48000))
    assert found.start_s == pytest.approx(0.021333)


def test_the_packet_answer_is_split_by_stream_with_its_flags_and_side_data() -> None:
    from src.services.privacy.video_burn import probe

    doc = {
        'packets': [
            {'stream_index': 0, 'pts': 0, 'dts': -1024, 'duration': 512, 'size': '8718', 'pos': '48',
             'flags': 'K__', 'data_hash': 'SHA256:aa'},
            {'stream_index': 1, 'pts': -1024, 'dts': -1024, 'duration': 1024, 'size': '185', 'pos': '12435',
             'flags': 'KD_', 'data_hash': 'SHA256:bb', 'side_data_list': [{'side_data_type': 'Skip Samples'}]},
            {'stream_index': 0, 'pts': 1536, 'dts': -512, 'duration': 512, 'size': '3669', 'pos': 'N/A',
             'flags': '___', 'data_hash': 'SHA256:cc',
             'side_data_list': [{'side_data_type': 'New Extradata'}]},
        ]
    }  # fmt: skip
    video, audio = probe.parse_packets(doc, 0, 1)
    assert [(p.pts, p.dts, p.key, p.pos, p.size, p.hash) for p in video] == [
        (0, -1024, True, 48, 8718, 'SHA256:aa'),
        (1536, -512, False, -1, 3669, 'SHA256:cc'),
    ]
    assert video[1].new_extradata
    assert not video[0].new_extradata
    assert audio[0].discard
    assert audio[0].key


def test_a_key_packet_is_walked_for_its_idr_its_sets_and_its_slices() -> None:
    from src.domain import h264_nal
    from src.domain.video_burn import Packet
    from src.services.privacy.video_burn import probe

    config = probe.parse_streams(STREAMS, nvdec=True).facts.config
    assert config is not None
    sps, pps, idr = config.sps[0], config.pps[0], bytes([0x65, 0x88, 0x80])
    sample = b''.join(len(u).to_bytes(4, 'big') + u for u in (sps, pps, idr))
    packets = [Packet(0, 0, 512, True, pos=48, size=len(sample)), Packet(512, 512, 512, False)]
    walked = probe.with_keyframes(packets, config, lambda _pos, _size: sample)
    assert walked[0].idr
    assert walked[0].sets == (sps, pps)
    assert walked[0].units == h264_nal.compared_units([idr])
    assert walked[1] == packets[1]
