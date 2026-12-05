"""The filtergraph of a render: its inputs, cuts, dissolves, blurred fills and the encode arguments."""

from __future__ import annotations

import pytest

from src.domain.framing import ASPECT_TOLERANCE
from src.domain.memory_timeline import FULL_FRAME, Preset, Rect
from src.services.library.render import ffmpeg_graph as g


FPS = 30
LANDSCAPE: Preset = 'landscape_1080p'
WIDE = 16 / 9
FOUR_THREE = 4 / 3
# A 16:9 crop of a 4:3 photo is 1 wide and 0.75 high.
CROP_43 = (0.0, 0.125, 1.0, 0.875)


def _shot(
    name: str,
    start_s: float,
    duration_s: float,
    transition: str = 'cut',
    *,
    photo_aspect: float = WIDE,
    from_: Rect = FULL_FRAME,
    to: Rect = FULL_FRAME,
    overlay: str | None = None,
) -> g.ShotInput:
    return g.ShotInput(
        image=f'{name}.jpg',
        start_s=start_s,
        duration_s=duration_s,
        transition=transition,  # type: ignore[arg-type]
        transition_s=0.5 if transition != 'cut' else 0.0,
        from_=from_,
        to=to,
        photo_aspect=photo_aspect,
        crop_box=g.shot_crop_box(from_, to),
        overlay=overlay,
    )


def _timeline() -> dict[str, object]:
    """Title card (3 s), a dissolve into shot a, a cut to shot b, a dissolve into shot c, end card."""
    return {
        'preset': LANDSCAPE,
        'fps': FPS,
        'shots': [
            _shot('a', 3.0, 2.4, 'dissolve'),
            _shot('b', 5.4, 2.4, 'cut', photo_aspect=FOUR_THREE, overlay='b_text.png'),
            _shot('c', 7.8, 3.0, 'dissolve', photo_aspect=FOUR_THREE, from_=CROP_43, to=CROP_43),
        ],
        'title_card': g.CardInput('title.png', 3.0),
        'end_card': g.CardInput('end.png', 3.0),
        'music': g.MusicInput('dawn.mp3', 4.0, -3.0, 1.0, 2.5),
    }


def test_inputs_are_the_cards_the_files_and_the_music_in_order() -> None:
    built = g.build_graph(**_timeline())  # type: ignore[arg-type]
    assert built.inputs == (
        ('-i', 'title.png'),
        ('-i', 'a.jpg'),
        ('-i', 'b.jpg'),
        ('-i', 'b_text.png'),
        ('-i', 'c.jpg'),
        ('-i', 'end.png'),
        ('-stream_loop', '-1', '-ss', '4', '-i', 'dawn.mp3'),
    )
    assert built.audio_label == 'aout'
    assert built.total_s == pytest.approx(13.8)


def test_a_cut_joins_by_concat_and_a_dissolve_by_xfade_at_the_next_start() -> None:
    graph = g.build_graph(**_timeline()).filter_complex  # type: ignore[arg-type]
    assert graph.count('concat=n=2:v=1:a=0') == 2  # runs (a, b) and (c, end)
    assert graph.count('xfade=transition=fade') == 2
    assert 'xfade=transition=fade:duration=0.5:offset=3[' in graph  # title -> a at 3.0 s
    assert 'xfade=transition=fade:duration=0.5:offset=7.8[' in graph  # b -> c at 7.8 s


def test_a_slide_is_an_xfade_that_slides_the_next_shot_in() -> None:
    timeline = _timeline()
    shots = list(timeline['shots'])  # type: ignore[call-overload]
    shots[2] = _shot('c', 7.8, 3.0, 'slide', photo_aspect=FOUR_THREE, from_=CROP_43, to=CROP_43)
    graph = g.build_graph(**{**timeline, 'shots': shots}).filter_complex
    assert 'xfade=transition=slideleft:duration=0.5:offset=7.8[' in graph  # b -> c
    assert graph.count('xfade=transition=fade') == 1  # title -> a


def test_a_clip_lasts_until_the_next_start_plus_the_next_dissolve() -> None:
    graph = g.build_graph(**_timeline()).filter_complex  # type: ignore[arg-type]
    # title 90 + 15 (dissolve into a); a 72; b 72 + 15 (dissolve into c); c 90; end 90
    for frames in (105, 72, 87, 90):
        assert f':d={frames}:s=1920x1080:fps=30' in graph
    assert graph.count(':d=90:s=1920x1080') == 2  # shot c and the end card


def test_a_shot_whose_rectangle_is_not_a_crop_of_the_preset_is_a_blurred_fill() -> None:
    graph = g.build_graph(**_timeline()).filter_complex  # type: ignore[arg-type]
    assert graph.count('gblur=sigma=40') == 1  # shot b: the whole 4:3 photo on 16:9
    assert 'force_original_aspect_ratio=increase' in graph
    assert 'force_original_aspect_ratio=decrease' in graph


def test_the_fill_test_is_the_framing_tolerance_not_a_copy() -> None:
    almost = (0.0, 0.0, 1.0, 1.0)
    inside = WIDE * (1 + ASPECT_TOLERANCE / 2)
    beyond = WIDE * (1 + ASPECT_TOLERANCE * 2)
    assert not g.needs_fill(almost, almost, inside, LANDSCAPE)
    assert g.needs_fill(almost, almost, beyond, LANDSCAPE)
    # one bad rectangle is enough, a person's own motion included
    assert g.needs_fill(CROP_43, (0.0, 0.0, 0.5, 0.5), FOUR_THREE, LANDSCAPE)


def test_a_crop_moves_with_zoompan_inside_its_file() -> None:
    graph = g.build_graph(**_timeline()).filter_complex  # type: ignore[arg-type]
    # shot c: the 90-frame clip, window = the whole file (a 16:9 crop of a 4:3 photo), no pad
    assert (
        "zoompan=z='1/(1+(0)*on/89)':x='iw*(0+(0)*on/89)':y='ih*(0+(0)*on/89)'"
        ':d=90:s=1920x1080:fps=30'
    ) in graph
    assert 'scale=iw*2:ih*2:flags=bicubic' in graph
    assert 'pad=' not in graph


def test_a_file_that_is_not_of_the_preset_aspect_is_padded_never_stretched() -> None:
    # two 16:9 crops of a 4:3 photo at opposite corners: their union is the whole 4:3 photo
    first, second = (0.0, 0.0, 0.4, 0.3), (0.6, 0.7, 1.0, 1.0)
    shot = _shot('p', 0.0, 3.0, photo_aspect=FOUR_THREE, from_=first, to=second)
    graph = g.build_graph(preset=LANDSCAPE, fps=FPS, shots=[shot]).filter_complex
    assert "pad=w='ceil(ih*1.777777778/2)*2':h='ceil(ih/2)*2':x='(ow-iw)/2':y=0" in graph
    # the window starts 0.125 of the padded width in: (1 - 0.75) / 2 of padding, then 0 of the file
    assert "x='iw*(0.125+(" in graph
    assert "z='1/(0.3+(" in graph  # 0.4 of the file's width, 0.75 of it padded


def test_an_overlay_is_laid_over_its_shot_only() -> None:
    graph = g.build_graph(**_timeline()).filter_complex  # type: ignore[arg-type]
    assert graph.count('overlay=x=0:y=0:format=auto') == 1
    assert '[3:v]' in graph


def test_the_music_is_trimmed_to_the_video_and_faded() -> None:
    graph = g.build_graph(**_timeline()).filter_complex  # type: ignore[arg-type]
    assert '[6:a]atrim=duration=13.8,asetpts=PTS-STARTPTS,volume=-3dB' in graph
    assert 'afade=t=in:st=0:d=1' in graph
    assert 'afade=t=out:st=11.3:d=2.5[aout]' in graph


def test_a_render_with_no_shot_is_refused() -> None:
    with pytest.raises(ValueError, match='at least one shot'):
        g.build_graph(preset=LANDSCAPE, fps=FPS, shots=[])


def test_the_file_of_a_shot_is_cut_at_1_12_of_the_output_long_side() -> None:
    assert g.crop_max_side(LANDSCAPE) == 2151  # ceil(1.12 * 1920)
    assert g.crop_max_side('portrait_1080p') == 2151


def test_the_crop_box_is_the_union_widened_outward_to_four_decimals() -> None:
    box = g.shot_crop_box((0.12345, 0.2, 0.5, 0.60001), (0.1, 0.25, 0.51, 0.6))
    assert box == (0.1, 0.2, 0.51, 0.6001)


def test_the_encode_is_libx264_on_the_cpu_and_nvenc_with_a_card() -> None:
    built = g.build_graph(**_timeline())  # type: ignore[arg-type]
    cpu = g.ffmpeg_arguments(built, graph_file='graph.txt', output='out.mp4', encoder='cpu')
    gpu = g.ffmpeg_arguments(built, graph_file='graph.txt', output='out.mp4', encoder='hardware')
    assert 'libx264' in cpu
    assert 'h264_nvenc' not in cpu
    assert 'h264_nvenc' in gpu
    assert 'libx264' not in gpu
    for command in (cpu, gpu):
        assert command[command.index('-/filter_complex') + 1] == 'graph.txt'
        assert command[command.index('-t') + 1] == '13.8'
        assert command[-1] == 'out.mp4'
        assert 'libfdk_aac' not in command


def test_the_arguments_hold_no_program_and_no_global_flag_the_runner_adds() -> None:
    built = g.build_graph(**_timeline())  # type: ignore[arg-type]
    command = g.ffmpeg_arguments(built, graph_file='graph.txt', output='out.mp4', encoder='cpu')
    assert command[0] == '-y'
    for owned in ('ffmpeg', '-nostdin', '-hide_banner', '-loglevel', '-progress'):
        assert owned not in command


def test_every_input_allows_only_the_file_protocol() -> None:
    built = g.build_graph(**_timeline())  # type: ignore[arg-type]
    command = g.ffmpeg_arguments(built, graph_file='graph.txt', output='out.mp4', encoder='cpu')
    assert len(built.inputs) >= 2
    assert command.count('-protocol_whitelist') == command.count('-i') == len(built.inputs)
    for words in built.inputs:
        guarded = ['-protocol_whitelist', 'file', *words]
        assert any(command[i : i + len(guarded)] == guarded for i in range(len(command)))
