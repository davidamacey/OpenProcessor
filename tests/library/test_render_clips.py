"""A render with clips: the graph's inputs and filters, and FFmpeg running it (chapter 14, lane L-MV).

The string tests need no program. The FFmpeg tests make a 4-second video with a 1 kHz tone and a music file
of a 220 Hz tone, run the graph on the CPU and measure the loudness of the music tone in the output while
the clip's sound plays and after it; they are skipped when there is no ``ffmpeg``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from src.services.library.render import ffmpeg_graph as g
from src.services.library.render.stale import is_stale


if TYPE_CHECKING:
    from pathlib import Path

    from src.schemas.curation.library_timeline import Transition

FULL = (0.0, 0.0, 1.0, 1.0)
LIMIT_S = 240
needs_ffmpeg = pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='no ffmpeg on this host')


def _still(
    image: str, start_s: float, duration_s: float, transition: Transition = 'cut'
) -> g.ShotInput:
    return g.ShotInput(
        image=image,
        start_s=start_s,
        duration_s=duration_s,
        transition=transition,
        transition_s=0.5 if transition == 'dissolve' else 0.0,
        from_=FULL,
        to=FULL,
        photo_aspect=16 / 9,
        crop_box=FULL,
    )


def _clip(
    video: str, start_s: float, shot_start_s: float, span_s: float, *, sound: bool = True
) -> g.ShotInput:
    return g.ShotInput(
        image=video,
        start_s=shot_start_s,
        duration_s=span_s,
        transition='cut',
        transition_s=0.0,
        from_=FULL,
        to=FULL,
        photo_aspect=16 / 9,
        crop_box=FULL,
        clip=g.ClipInput(start_s=start_s, end_s=start_s + span_s, with_sound=sound),
    )


MUSIC = g.MusicInput(path='/m/track.mp3', start_s=0.0, gain_db=-3.0, fade_in_s=0.0, fade_out_s=0.0)


def _graph(shots: list[g.ShotInput], music: g.MusicInput | None = MUSIC) -> g.BuiltGraph:
    return g.build_graph(preset='landscape_1080p', fps=30, shots=shots, music=music)


def test_a_clip_is_an_input_with_an_accurate_seek_and_the_duration_it_plays() -> None:
    built = _graph([_still('/p/a.jpg', 0.0, 2.0), _clip('/v/v.mov', 71.0, 2.0, 4.0)])
    words = built.inputs[1]
    assert words[:4] == ('-ss', '71', '-t', '4')
    assert words[-2:] == ('-i', '/v/v.mov')
    assert words[words.index('-f') : words.index('-f') + 2] == ('-f', 'mov')


def test_a_clip_is_scaled_padded_to_the_preset_and_held_to_the_frame_rate() -> None:
    built = _graph([_clip('/v/v.mov', 0.0, 0.0, 4.0)])
    chain = built.filter_complex
    assert 'fps=30' in chain
    assert 'scale=1920:1080:force_original_aspect_ratio=decrease' in chain
    assert 'pad=1920:1080' in chain
    assert 'trim=end_frame=120' in chain


def test_the_clips_sound_ducks_the_music_with_a_sidechain_compressor() -> None:
    built = _graph([_still('/p/a.jpg', 0.0, 2.0), _clip('/v/v.mov', 5.0, 2.0, 3.0)])
    graph = built.filter_complex
    assert 'adelay=2000:all=1' in graph  # the sound starts where the shot starts
    assert re.search(r'\[music\]\[sc\]sidechaincompress=threshold=[\d.]+:ratio=\d+', graph)
    assert built.audio_label == 'aout'


def test_a_clip_with_no_sound_leaves_the_music_alone() -> None:
    built = _graph([_still('/p/a.jpg', 0.0, 2.0), _clip('/v/v.mov', 5.0, 2.0, 3.0, sound=False)])
    assert 'sidechaincompress' not in built.filter_complex
    assert 'adelay' not in built.filter_complex
    assert built.audio_label == 'aout'


def test_clips_with_sound_and_no_music_make_the_audio_of_the_clips_alone() -> None:
    built = _graph([_clip('/v/v.mov', 5.0, 0.0, 3.0)], music=None)
    assert 'sidechaincompress' not in built.filter_complex
    assert built.audio_label == 'aout'
    assert 'apad=whole_dur=3' in built.filter_complex


def test_a_slideshow_of_stills_has_no_audio_filter_but_the_musics() -> None:
    built = _graph([_still('/p/a.jpg', 0.0, 2.0)])
    assert 'sidechaincompress' not in built.filter_complex
    assert 'adelay' not in built.filter_complex


def test_every_clip_input_allows_only_the_file_protocol() -> None:
    built = _graph([_clip('/v/v.mov', 5.0, 0.0, 3.0)])
    arguments = g.ffmpeg_arguments(built, graph_file='/w/g.txt', output='/o.mp4', encoder='cpu')
    seek_at = arguments.index('-ss')
    assert arguments[seek_at - 2 : seek_at] == ['-protocol_whitelist', 'file']


# --- FFmpeg runs the graph -------------------------------------------------------------------


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=LIMIT_S, check=False)


def _make(command: list[str]) -> None:
    done = _run(['ffmpeg', '-v', 'error', '-y', *command])
    assert done.returncode == 0, done.stderr


def _band_db(path: str, start_s: float, end_s: float, hz: int) -> float:
    """The mean volume (dB) of the audio of ``path`` between two times in a narrow band around ``hz``
    (``volumedetect`` after ``bandpass``), so the music tone and the clip's tone are told apart."""
    done = _run(
        [
            'ffmpeg',
            '-v',
            'info',
            '-ss',
            str(start_s),
            '-t',
            str(end_s - start_s),
            '-i',
            path,
            '-vn',
            '-af',
            f'bandpass=f={hz}:width_type=h:w=60,volumedetect',
            '-f',
            'null',
            '-',
        ]
    )
    found = re.search(r'mean_volume: (-?[\d.]+) dB', done.stderr)
    assert found, done.stderr
    return float(found.group(1))


def _ffmpeg_major() -> int:
    found = re.search(r'ffmpeg version n?(\d+)', _run(['ffmpeg', '-version']).stdout)
    return int(found.group(1)) if found else 0


def _encode(tmp: Path, built: g.BuiltGraph) -> str:
    graph_file = tmp / 'graph.txt'
    graph_file.write_text(built.filter_complex, 'utf-8')
    output = str(tmp / 'out.mp4')
    command = [
        'ffmpeg',
        '-v',
        'error',
        *g.ffmpeg_arguments(built, graph_file=str(graph_file), output=output, encoder='cpu'),
    ]
    if _ffmpeg_major() < 7:  # `-/filter_complex` is FFmpeg 7.0; the graph text is the same
        at = command.index('-/filter_complex')
        command[at : at + 2] = ['-filter_complex', built.filter_complex]
    done = _run(command)
    assert done.returncode == 0, done.stderr
    return output


def _fixtures(tmp: Path, *, with_audio: bool) -> tuple[str, str, g.MusicInput]:
    still = str(tmp / 'still.png')
    _make(['-f', 'lavfi', '-i', 'color=c=0x3060a0:s=1280x720', '-frames:v', '1', still])
    video = str(tmp / 'clip.mov')
    sources = ['-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=25:duration=6']
    if with_audio:
        sources += ['-f', 'lavfi', '-i', 'sine=frequency=1000:duration=6']
    codecs = ['-c:a', 'aac'] if with_audio else []
    _make([*sources, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', *codecs, video])
    music = str(tmp / 'music.wav')
    _make(['-f', 'lavfi', '-i', 'sine=frequency=220:duration=12', music])
    return still, video, g.MusicInput(music, 0.0, -3.0, 0.0, 0.0)


def _three_shots(still: str, video: str, *, sound: bool) -> list[g.ShotInput]:
    """A still for 2 s, a 3 s clip of the video from its second 1, a still for 2 s."""
    return [
        _still(still, 0.0, 2.0),
        _clip(video, 1.0, 2.0, 3.0, sound=sound),
        _still(still, 5.0, 2.0),
    ]


@needs_ffmpeg
def test_the_sound_of_a_clip_plays_and_the_music_is_at_least_6_db_lower_under_it(
    tmp_path: Path,
) -> None:
    still, video, music = _fixtures(tmp_path, with_audio=True)
    built = _graph(_three_shots(still, video, sound=True), music)
    output = _encode(tmp_path, built)
    assert built.total_s == pytest.approx(7.0)
    music_before = _band_db(output, 0.3, 1.7, 220)
    music_under = _band_db(output, 2.4, 4.6, 220)
    music_after = _band_db(output, 5.8, 6.9, 220)
    assert music_under <= music_before - 6
    assert music_after == pytest.approx(music_before, abs=1.0)  # the music comes back
    assert _band_db(output, 2.4, 4.6, 1000) > -45  # the clip's own sound is there
    assert (
        _band_db(output, 0.3, 1.7, 1000) < -55
    )  # and only while the clip plays (the rest is leakage)


@needs_ffmpeg
def test_a_clip_with_no_sound_keeps_the_music_at_its_level(tmp_path: Path) -> None:
    still, video, music = _fixtures(tmp_path, with_audio=True)
    built = _graph(_three_shots(still, video, sound=False), music)
    output = _encode(tmp_path, built)
    before = _band_db(output, 0.3, 1.7, 220)
    assert _band_db(output, 2.4, 4.6, 220) == pytest.approx(before, abs=1.0)
    assert _band_db(output, 2.4, 4.6, 1000) < -55  # the tone of the music's own skirts, not a voice


@needs_ffmpeg
def test_a_clip_whose_file_has_no_audio_stream_keeps_the_music(tmp_path: Path) -> None:
    still, video, music = _fixtures(tmp_path, with_audio=False)
    built = _graph(_three_shots(still, video, sound=False), music)
    output = _encode(tmp_path, built)
    before = _band_db(output, 0.3, 1.7, 220)
    assert _band_db(output, 2.4, 4.6, 220) == pytest.approx(before, abs=1.0)


@needs_ffmpeg
def test_the_clip_alone_with_no_music_is_the_sound_of_the_video(tmp_path: Path) -> None:
    still, video, _music = _fixtures(tmp_path, with_audio=True)
    built = _graph(_three_shots(still, video, sound=True), None)
    output = _encode(tmp_path, built)
    assert _band_db(output, 2.4, 4.6, 1000) > -45
    probe = _run(['ffmpeg', '-i', output, '-f', 'null', '-'])
    assert 'Audio:' in probe.stderr


def test_a_render_made_before_an_exclusion_is_stale_when_the_clips_video_is_covered() -> None:
    # the clip's member row is its video's photo (key 12); the rule now covers it
    assert is_stale(3, [11, 12, 13], {11, 13})
    assert not is_stale(3, [11, 12, 13], {11, 12, 13})
