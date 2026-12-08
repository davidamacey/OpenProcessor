"""The WebVTT form of a caption file: parsed by webvtt-py, bounded, and normalised (chapter 14, L-VCAP)."""

from __future__ import annotations

import io

import pytest
import webvtt

from src.domain import video_words, webvtt as captions
from src.domain.webvtt import CaptionRefusedError, normalise


BOM = b'\xef\xbb\xbf'
SRT = (
    BOM
    + b'1\r\n00:00:01,000 --> 00:00:04,000\r\n<i>Hello</i> <font color="red">there</font> &amp; you\r\nsecond line\r\n\r\n'
    b'2\r\n00:00:02,500 --> 00:00:03,250\r\noverlaps the first\r\n\r\n'
    b'3\r\n01:02:03,004 --> 01:02:05,999\r\nan hour in\r\n'
)


def _reread(vtt: str) -> list[tuple[int, int, str]]:
    read = webvtt.WebVTT.from_buffer(io.BytesIO(vtt.encode()), format='vtt')
    return [(c.start_in_milliseconds, c.end_in_milliseconds, c.text) for c in read.captions]


def test_an_srt_with_overlapping_cues_html_tags_and_a_bom_becomes_webvtt_with_equal_times_and_text() -> (
    None
):
    track = normalise(SRT, 'srt')
    assert track.vtt.startswith('WEBVTT')
    assert [(c.start_ms, c.end_ms) for c in track.cues] == [
        (1000, 4000),
        (2500, 3250),
        (3_723_004, 3_725_999),
    ]
    assert [c.text for c in track.cues] == [
        'Hello there & you\nsecond line',
        'overlaps the first',
        'an hour in',
    ]
    # the file served is the same cues again, tags kept where WebVTT has them
    again = _reread(track.vtt)
    assert [(s, e) for s, e, _ in again] == [(c.start_ms, c.end_ms) for c in track.cues]
    assert '<i>Hello</i>' in track.vtt


def test_a_webvtt_file_is_read_and_written_again_with_the_same_cues() -> None:
    source = b'WEBVTT\n\n00:01.000 --> 00:02.500\nfirst\n\n00:03.000 --> 00:04.000\nsecond\n'
    track = normalise(source, 'vtt')
    assert [(c.start_ms, c.end_ms, c.text) for c in track.cues] == [
        (1000, 2500, 'first'),
        (3000, 4000, 'second'),
    ]


def test_a_file_over_the_byte_bound_is_refused_with_its_sentence_before_it_is_parsed() -> None:
    with pytest.raises(CaptionRefusedError) as refused:
        normalise(b'x' * (captions.MAX_BYTES + 1), 'srt')
    assert refused.value.reason == 'caption_too_large'
    assert str(refused.value) == video_words.CAPTION_REFUSAL_WORDS['caption_too_large']


def test_a_file_over_the_cue_bound_is_refused_with_its_sentence() -> None:
    cue = '{n}\n00:00:{s:02d},000 --> 00:00:{s:02d},500\nline\n\n'
    body = ''.join(cue.format(n=n, s=n % 60) for n in range(1, captions.MAX_CUES + 2))
    assert len(body) < captions.MAX_BYTES  # the cue bound is what refuses it, not the byte bound
    with pytest.raises(CaptionRefusedError) as refused:
        normalise(body.encode(), 'srt')
    assert refused.value.reason == 'caption_too_many_cues'
    assert video_words.CAPTION_REFUSAL_WORDS['caption_too_many_cues'] in str(refused.value)


@pytest.mark.parametrize(
    ('data', 'fmt', 'reason'),
    [
        (b'this is not a subtitle file\n', 'srt', 'caption_unreadable'),
        (b'not webvtt at all', 'vtt', 'caption_unreadable'),
        (b'', 'srt', 'caption_unreadable'),
        (b'1\n00:00:01,000 --> 00:00:02,000\n\n', 'srt', 'caption_empty'),
    ],
)
def test_a_file_that_is_no_caption_file_or_holds_no_words_is_refused_by_name(
    data: bytes, fmt: str, reason: str
) -> None:
    with pytest.raises(CaptionRefusedError) as refused:
        normalise(data, fmt)  # type: ignore[arg-type]
    assert refused.value.reason == reason


def test_bytes_that_are_not_text_in_the_encoding_are_replaced_not_refused() -> None:
    track = normalise(b'1\n00:00:01,000 --> 00:00:02,000\ncaf\xe9\n', 'srt')
    assert track.cues[0].text == 'caf�'


def test_every_refusal_reason_has_a_sentence() -> None:
    assert set(captions.REFUSALS) <= set(video_words.CAPTION_REFUSAL_WORDS)


def test_blank_lines_before_the_byte_order_mark_do_not_make_a_file_unreadable() -> None:
    track = normalise(b'\r\n' + BOM + b'1\r\n00:00:01,000 --> 00:00:02,000\r\nhello\r\n', 'srt')
    assert [(c.start_ms, c.text) for c in track.cues] == [(1000, 'hello')]


def test_a_cue_keeps_the_speaker_of_its_voice_span_unescaped_and_a_cue_without_one_has_none() -> (
    None
):
    source = (
        b'WEBVTT\n\n00:01.000 --> 00:02.000\n<v Ann &amp; Bo>hello</v>\n\n'
        b'00:03.000 --> 00:04.000\nno voice\n\n'
        b'00:05.000 --> 00:06.000\n<v.loud Cy>shouting</v>\n'
    )
    track = normalise(source, 'vtt')
    assert [(c.speaker, c.text) for c in track.cues] == [
        ('Ann & Bo', 'hello'),
        (None, 'no voice'),
        ('Cy', 'shouting'),
    ]
