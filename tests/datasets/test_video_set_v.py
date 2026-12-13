"""Tests for scripts/datasets/video_set_v.py (chapter 14, lane DV14).

Offline: no download, no ffmpeg, no ExifTool. The fetch is driven through a monkeypatched downloader, the
derive and crafted-file builders are checked as pure functions (argument lists, patched bytes), and the
manifest and truth schemas are validated on small documents.
"""

from __future__ import annotations

import copy
import inspect
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import pytest

from scripts.datasets import (
    _video_set_v_core as vs_core,
    _video_set_v_crafted as vs_crafted,
    _video_set_v_derive as vs_derive,
    _video_set_v_fetch as vs_fetch,
    _video_set_v_ffmpeg as vs_ffmpeg,
    _video_set_v_truth as vs_truth,
    _video_set_v_verify as vs_verify,
    video_set_v as v,
)
from scripts.datasets._common import FetchError
from src.schemas.curation.library_video_analysis import VideoRefusal


SHA = 'a' * 64


def _entry(**over: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'id': 'cv_1',
        'path': 'commons/cv_1.webm',
        'kind': 'source',
        'source_id': 'commons',
        'source_url': 'https://commons.wikimedia.org/wiki/File:A.webm',
        'licence': 'CC-BY-SA-4.0',
        'licence_text': 'CC BY-SA 4.0',
        'licence_basis': 'page',
        'author': 'Someone',
        'sha256': SHA,
        'size': 10,
        'truth_ok': True,
        'facts': {'video_codec': 'vp9', 'width': 1280, 'height': 720, 'duration_s': 12.0},
    }
    entry.update(over)
    return entry


def _doc(*entries: dict[str, Any]) -> dict[str, Any]:
    return {'schema': vs_core.SCHEMA, 'set': 'video_set_v', 'tools': {}, 'files': list(entries)}


# --- licences -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('text', 'want'),
    [
        ('CC BY-SA 4.0', 'CC-BY-SA-4.0'),
        ('CC BY 3.0', 'CC-BY-3.0'),
        ('CC BY-SA 3.0 de', 'CC-BY-SA-3.0'),
        ('CC BY 2.0', 'CC-BY-2.0'),
        ('CC0', 'CC0-1.0'),
        ('CC0 1.0 Universal', 'CC0-1.0'),
        ('Public domain', 'PD'),
        ('PD-USGov-NASA', 'PD'),
    ],
)
def test_the_allowed_licences_are_normalised(text: str, want: str) -> None:
    assert vs_core.licence_id(text) == want
    assert vs_core.is_allowed_licence(want)


@pytest.mark.parametrize(
    'text',
    [
        'CC BY-NC 4.0',
        'CC BY-NC-SA 3.0',
        'CC BY-ND 4.0',
        'CC BY-NC-ND 2.0',
        'GFDL',
        'Copyrighted free use',
        '',
    ],
)
def test_non_commercial_no_derivatives_and_unknown_licences_are_refused(text: str) -> None:
    with pytest.raises(vs_core.LicenceRefusedError):
        vs_core.licence_id(text)


def test_apache_is_allowed_only_on_the_repository_basis() -> None:
    assert vs_core.is_allowed_licence('Apache-2.0')
    bad = _entry(licence='Apache-2.0', licence_basis='page')
    assert any('repo' in e for e in vs_core.validate_manifest(_doc(bad)))


# --- manifest schema ------------------------------------------------------------------------------------


def test_a_valid_manifest_has_no_errors() -> None:
    assert vs_core.validate_manifest(_doc(_entry())) == []


@pytest.mark.parametrize('missing', sorted(vs_core.REQUIRED_KEYS))
def test_every_required_key_is_checked(missing: str) -> None:
    entry = _entry()
    del entry[missing]
    assert any(missing in e for e in vs_core.validate_manifest(_doc(entry)))


@pytest.mark.parametrize(
    ('over', 'word'),
    [
        ({'sha256': 'xyz'}, 'sha256'),
        ({'size': -1}, 'size'),
        ({'author': ''}, 'author'),
        ({'licence': 'CC-BY-NC-4.0'}, 'licence'),
        ({'kind': 'mystery'}, 'kind'),
        ({'path': '../escape.webm'}, 'path'),
        ({'facts': {'video_codec': 'vp9'}}, 'facts'),
    ],
)
def test_a_bad_field_is_named(over: dict[str, Any], word: str) -> None:
    assert any(word in e for e in vs_core.validate_manifest(_doc(_entry(**over))))


def test_duplicate_ids_and_paths_are_refused() -> None:
    errors = vs_core.validate_manifest(_doc(_entry(), _entry()))
    assert any('duplicate id' in e for e in errors)
    assert any('duplicate path' in e for e in errors)


def test_a_derived_file_must_name_an_existing_source_and_its_operation() -> None:
    derived = _entry(id='d1', path='derived/d1.mp4', kind='derived', derived_from=['nope'])
    errors = vs_core.validate_manifest(_doc(_entry(), derived))
    assert any('derived_from' in e for e in errors)
    assert any('derive' in e for e in errors)
    derived.update(derived_from=['cv_1'], derive={'op': 'phone_h264', 'args': ['-i']})
    assert vs_core.validate_manifest(_doc(_entry(), derived)) == []


def test_repository_licensed_files_never_carry_truth() -> None:
    gopro = _entry(licence='Apache-2.0', licence_basis='repo', truth_ok=True)
    assert any('truth_ok' in e for e in vs_core.validate_manifest(_doc(gopro)))
    gopro['truth_ok'] = False
    assert vs_core.validate_manifest(_doc(gopro)) == []
    assert vs_core.SOURCES['gopro'].truth_ok is False
    assert vs_core.SOURCES['gopro'].basis == 'repo'


def test_a_crafted_file_needs_a_known_refusal_code() -> None:
    crafted = _entry(
        id='x1', path='crafted/x1.mp4', kind='video_crafted', facts={}, expected_refusal='nope'
    )
    assert any('expected_refusal' in e for e in vs_core.validate_manifest(_doc(crafted)))
    crafted['expected_refusal'] = 'video_unreadable'
    assert vs_core.validate_manifest(_doc(crafted)) == []


def test_every_source_licence_is_on_the_allow_list() -> None:
    for source in vs_core.SOURCES.values():
        assert vs_core.is_allowed_licence(source.licence), source.id
        assert source.author, source.id


# --- sizes, budget, plan --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('text', 'want'), [('500', 500), ('2K', 2048), ('3M', 3 * 1024**2), ('30G', 30 * 1024**3)]
)
def test_a_size_with_a_suffix_is_read(text: str, want: int) -> None:
    assert vs_core.parse_size(text) == want


def test_a_bad_size_is_refused() -> None:
    with pytest.raises(ValueError, match='size'):
        vs_core.parse_size('lots')


def _planned(pid: str, size: int | None) -> vs_fetch.Planned:
    return vs_fetch.Planned(
        id=pid, source_id='commons', url=f'https://example.invalid/{pid}', rel=f'commons/{pid}.webm',
        kind='source', size=size, licence='CC-BY-4.0', licence_text='CC BY 4.0', author='A', basis='page',
        truth_ok=True,
    )  # fmt: skip


def test_the_budget_refuses_a_plan_above_it_and_an_unknown_size() -> None:
    items = [_planned('a', 600), _planned('b', 500)]
    assert vs_fetch.check_budget(items, 1100) == 1100
    with pytest.raises(vs_fetch.BudgetExceededError, match='1100'):
        vs_fetch.check_budget(items, 1099)
    with pytest.raises(FetchError, match='no size'):
        vs_fetch.check_budget([*items, _planned('c', None)], 10**9)


def test_the_plan_prints_its_total_by_source(capsys: pytest.CaptureFixture[str]) -> None:
    vs_fetch.print_plan([_planned('a', 600), _planned('b', 500)], 2000)
    out = capsys.readouterr().out
    assert 'commons' in out
    assert '1100' in out
    assert '2000' in out


def test_nothing_is_downloaded_when_the_plan_is_over_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(vs_fetch, 'download', lambda *a, **k: calls.append(str(a)))
    with pytest.raises(vs_fetch.BudgetExceededError):
        vs_fetch.download_plan([_planned('a', 600)], tmp_path, max_bytes=100)
    assert calls == []


def test_a_download_is_capped_at_its_planned_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def fake(url: str, dest: Path, **kw: Any) -> Path:
        seen.update(kw)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'x' * 10)
        return dest

    monkeypatch.setattr(vs_fetch, 'download', fake)
    got = vs_fetch.download_plan([_planned('a', 10)], tmp_path, max_bytes=100)
    assert seen['max_bytes'] == 10 + vs_core.SIZE_SLACK
    assert (tmp_path / 'commons/a.webm').read_bytes() == b'x' * 10
    assert got == [tmp_path / 'commons/a.webm']


# --- Commons --------------------------------------------------------------------------------------------


def _page(licence: str = 'CC BY-SA 4.0', **info: Any) -> dict[str, Any]:
    base = {
        'url': 'https://upload.wikimedia.org/x/A.webm', 'descriptionurl': 'https://commons.wikimedia.org/wiki/File:A.webm',
        'size': 5_000_000, 'mime': 'video/webm', 'user': 'Uploader', 'duration': 30.5, 'sha1': 'b' * 40,
        'width': 1280, 'height': 720,
        'extmetadata': {
            'LicenseShortName': {'value': licence}, 'Artist': {'value': '<a href="x">Jane &amp; Co</a>'},
        },
    }  # fmt: skip
    base.update(info)
    return {'pageid': 7, 'title': 'File:A.webm', 'imageinfo': [base]}


def test_a_commons_clip_is_read_with_its_licence_and_author() -> None:
    got = vs_fetch.commons_clip(_page(), category='Dogs')
    assert got is not None
    assert got['licence'] == 'CC-BY-SA-4.0'
    assert got['author'] == 'Jane & Co'
    assert got['duration_s'] == 30.5
    assert got['id'] == 'cv_7'


@pytest.mark.parametrize(
    'page',
    [
        _page('CC BY-NC 4.0'),
        _page('CC BY-ND 2.0'),
        _page(duration=5.0),
        _page(duration=300.0),
        _page(mime='image/jpeg'),
        _page(size=vs_core.MAX_CLIP_BYTES + 1),
        _page(user=''),
    ],
)
def test_a_clip_that_fails_a_bar_is_dropped(page: dict[str, Any]) -> None:
    assert vs_fetch.commons_clip(page, category='Dogs') is None


def test_the_clip_selection_is_seeded_balanced_and_sorted() -> None:
    pool = [
        {'id': f'cv_{i}', 'category': 'A' if i % 3 else 'B', 'page_id': i} for i in range(1, 61)
    ]  # fmt: skip
    one = vs_fetch.select_clips(pool, 30, seed=14)
    two = vs_fetch.select_clips(list(reversed(pool)), 30, seed=14)
    assert [c['id'] for c in one] == [c['id'] for c in two]
    assert len(one) == 30
    assert {c['category'] for c in one} == {'A', 'B'}


def test_a_category_set_short_of_the_minimum_stops_with_the_count() -> None:
    with pytest.raises(FetchError, match=r'\b12\b.*\b150\b'):
        vs_fetch.require_clip_count([{'id': str(i)} for i in range(12)], 150)


def test_the_s3_listing_is_parsed() -> None:
    xml = (
        '<ListBucketResult><IsTruncated>true</IsTruncated><NextContinuationToken>tok</NextContinuationToken>'
        '<Contents><Key>sparks/a.mp4</Key><Size>12</Size></Contents>'
        '<Contents><Key>sparks/b.tif</Key><Size>5</Size></Contents></ListBucketResult>'
    )
    keys, token = vs_fetch.parse_s3_listing(xml)
    assert keys == [('sparks/a.mp4', 12), ('sparks/b.tif', 5)]
    assert token == 'tok'
    assert vs_fetch.parse_s3_listing(
        '<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>'
    ) == ([], None)


# --- stream facts ---------------------------------------------------------------------------------------

FFMPEG_INFO = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mp4':
  Duration: 00:01:02.50, start: 0.000000, bitrate: 5830 kb/s
  Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668), yuv420p10le(tv, bt2020nc/bt2020/smpte2084), 1920x1080 [SAR 1:1 DAR 16:9], 5700 kb/s, 59.94 fps, 59.94 tbr, 60k tbn (default)
      Side data:
        displaymatrix: rotation of -90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706d), 48000 Hz, stereo, fltp, 128 kb/s (default)
"""


def test_the_stream_facts_come_from_the_ffmpeg_banner() -> None:
    facts = vs_core.parse_ffmpeg_info(FFMPEG_INFO)
    assert facts == {
        'container': 'mov,mp4,m4a,3gp,3g2,mj2', 'duration_s': 62.5, 'video_codec': 'hevc', 'profile': 'Main 10',
        'codec_tag': 'hvc1', 'pix_fmt': 'yuv420p10le', 'transfer': 'smpte2084', 'width': 1920, 'height': 1080,
        'fps': 59.94, 'rotation_deg': -90.0, 'audio_codec': 'aac', 'audio_rate': 48000,
    }  # fmt: skip


def test_a_file_with_no_video_stream_has_no_video_facts() -> None:
    facts = vs_core.parse_ffmpeg_info(
        "Input #0, flac, from 'a.flac':\n  Duration: 00:00:12.00, bitrate: 5 kb/s\n"
    )
    assert 'video_codec' not in facts
    assert facts['duration_s'] == 12.0


def test_the_video_refusal_codes_are_the_wire_models() -> None:
    assert set(vs_core.VIDEO_REFUSALS) == set(get_args(VideoRefusal))


def test_the_manifest_survives_a_round_trip(tmp_path: Path) -> None:
    doc = _doc(_entry())
    path = tmp_path / 'm.json'
    vs_core.save_manifest(path, doc)
    again = vs_core.load_manifest(path)
    assert again == doc
    assert copy.deepcopy(again) == doc


# --- data root, sample, verify, existing clips ----------------------------------------------------------


def test_the_data_folder_comes_from_the_option_or_the_environment_never_from_the_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(vs_core.DATA_ROOT_ENV, raising=False)
    args = v.build_parser().parse_args(['--fetch'])
    assert args.data_root is None
    assert args.max_bytes == vs_core.DEFAULT_MAX_BYTES
    with pytest.raises(FetchError, match='data folder'):
        v.require_root(args)
    monkeypatch.setenv(vs_core.DATA_ROOT_ENV, '/from/env')
    assert v.build_parser().parse_args(['--verify']).data_root.as_posix() == '/from/env'
    args = v.build_parser().parse_args(['--fetch', '--data-root', '/x', '--max-bytes', '2G'])
    assert (args.data_root.as_posix(), args.max_bytes) == ('/x', 2 * 1024**3)
    with pytest.raises(FetchError, match='old public clips'):
        v.require_root(args)


def _files() -> list[dict[str, Any]]:
    derived = [
        _entry(id=f'p{i}', path=f'd/p{i}.mp4', kind='derived', size=1000 * (i + 1),
               derive={'op': 'phone_h264', 'args': []}, derived_from=['x'])
        for i in range(4)
    ]  # fmt: skip
    return [_entry(id='ex_jellyfin_1080p_avc_3M', size=100, path='e/a.mp4'), *derived]


def test_the_sample_follows_the_fixed_list_and_never_passes_its_budget() -> None:
    assert vs_fetch.select_sample(_files(), 10_000) == [
        'ex_jellyfin_1080p_avc_3M',
        'p0',
        'p1',
        'p2',
    ]
    got = vs_fetch.select_sample(_files(), 2_000)
    assert got == ['ex_jellyfin_1080p_avc_3M', 'p0']
    assert sum(e['size'] for e in _files() if e['id'] in got) <= 2_000


def test_the_sample_is_copied_and_hash_checked(tmp_path: Path) -> None:
    root, dest = tmp_path / 'nas', tmp_path / 'local'
    (root / 'e').mkdir(parents=True)
    data = b'z' * 100
    (root / 'e/a.mp4').write_bytes(data)
    import hashlib

    entry = _entry(
        id='ex_jellyfin_1080p_avc_3M',
        path='e/a.mp4',
        size=100,
        sha256=hashlib.sha256(data).hexdigest(),
    )
    doc = _doc(entry)
    assert [p.name for p in vs_fetch.copy_sample(root, dest, doc, 1000)] == ['a.mp4']
    entry['sha256'] = SHA
    with pytest.raises(FetchError, match='sha256'):
        vs_fetch.copy_sample(root, tmp_path / 'again', doc, 1000)


def test_verify_finds_a_missing_a_short_and_a_changed_file(tmp_path: Path) -> None:
    import hashlib

    (tmp_path / 'commons').mkdir()
    good = b'abc'
    (tmp_path / 'commons/cv_1.webm').write_bytes(good)
    ok = _entry(size=3, sha256=hashlib.sha256(good).hexdigest())
    assert vs_verify.verify(_doc(ok), tmp_path, quick=False) == []
    assert any(
        'missing' in e
        for e in vs_verify.verify(
            _doc(_entry(id='cv_2', path='commons/cv_2.webm')), tmp_path, quick=True
        )
    )
    assert any('size' in e for e in vs_verify.verify(_doc({**ok, 'size': 9}), tmp_path, quick=True))
    assert any(
        'sha256' in e for e in vs_verify.verify(_doc({**ok, 'sha256': SHA}), tmp_path, quick=False)
    )


def test_only_the_card_s_public_clips_are_linked_never_other_repositories(tmp_path: Path) -> None:
    rows = [
        {'file': 'jellyfin_1080p_avc_3M.mp4'}, {'file': 'derived_hevc_hev1_1080p.mp4'},
        {'file': 'gpmf/gpmf-parser__hero8.mp4'}, {'file': 'gpmf/GoProX__GL012297_lrv.mp4'},
        {'file': 'gpmf/hf-uk-road-dashcam__x.mp4'}, {'file': 'private/x.mp4'},
    ]  # fmt: skip
    import json

    (tmp_path / 'video_testset').mkdir()
    (tmp_path / 'video_testset' / 'MANIFEST.json').write_text(json.dumps(rows))
    assert [r['file'] for r in vs_fetch.existing_rows(tmp_path)] == [
        'jellyfin_1080p_avc_3M.mp4', 'derived_hevc_hev1_1080p.mp4', 'gpmf/gpmf-parser__hero8.mp4',
    ]  # fmt: skip
    assert (
        vs_fetch.existing_source(rows[2], tmp_path)
        .as_posix()
        .endswith('video_testset/gpmf/gpmf-parser__hero8.mp4')
    )
    assert (
        vs_fetch.existing_source(rows[0], tmp_path)
        .as_posix()
        .endswith('video_testset_public/jellyfin_1080p_avc_3M.mp4')
    )


def test_the_manifest_notes_record_the_coordinator_decision() -> None:
    assert any('NAS' in n and 'sample' in n for n in vs_fetch.NOTES)


# --- derive: subtitles, argument lists, the job list ------------------------------------------------------

SRT = """1
00:00:01,000 --> 00:00:03,500
Hello there.

2
00:00:04,000 --> 00:00:06,000
Second line
two rows

3
00:01:00,000 --> 00:01:02,000
Late cue
"""


def test_srt_cues_are_read_rebased_and_written_back() -> None:
    cues = vs_derive.parse_srt(SRT)
    assert [(c.start_s, c.end_s, c.text) for c in cues] == [
        (1.0, 3.5, 'Hello there.'), (4.0, 6.0, 'Second line\ntwo rows'), (60.0, 62.0, 'Late cue'),
    ]  # fmt: skip
    window = vs_derive.rebase_cues(cues, 2.0, 10.0)
    assert [(c.start_s, c.end_s) for c in window] == [(0.0, 1.5), (2.0, 4.0)]
    assert vs_derive.format_srt(window).startswith(
        '1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n2\n'
    )
    assert vs_derive.format_vtt(window).startswith(
        'WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello there.\n'
    )
    assert vs_derive.parse_srt(vs_derive.format_srt(window)) == window


def test_caption_windows_hold_at_least_three_cues_and_do_not_overlap_while_there_is_room() -> None:
    cues = [vs_derive.Cue(float(t), t + 1.0, f'c{t}') for t in range(0, 300, 5)]
    starts = vs_derive.pick_windows(cues, 4, 60.0)
    assert len(starts) == 4
    assert all(b - a >= 60.0 for a, b in itertools.pairwise(starts))
    assert all(len(vs_derive.rebase_cues(cues, s, 60.0)) >= 3 for s in starts)
    assert (
        len(vs_derive.pick_windows(cues, 8, 60.0)) == 8
    )  # half-window overlap once the film has no more room
    assert vs_derive.pick_windows([vs_derive.Cue(1, 2, 'a')], 3, 60.0) == []


def test_the_av1_encoder_is_read_from_the_builds_list() -> None:
    listing = ' V....D libx264   H.264\n V..... libsvtav1  SVT-AV1\n V....D libaom-av1 libaom\n'
    assert vs_ffmpeg.pick_av1_encoder(listing) == 'libsvtav1'
    assert vs_ffmpeg.pick_av1_encoder(' V....D libaom-av1 libaom\n') == 'libaom-av1'
    with pytest.raises(FetchError, match='AV1'):
        vs_ffmpeg.pick_av1_encoder(' V....D libx264 H.264\n')


def test_the_derive_arguments_are_exactly_the_planned_strings() -> None:
    scale = 'scale=w=1920:h=1080:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30'
    base = ['-hide_banner', '-nostdin', '-y', '-loglevel', 'error']
    extras = ['-map_chapters', '-1', '-dn']
    assert vs_ffmpeg.phone_h264('/r/in.webm', '/r/out.mp4', 2) == [
        *base, '-i', '/r/in.webm', '-map', '0:v:0', '-map', '0:a:0?', '-vf', scale, '-c:v', 'libx264', '-preset',
        'medium', '-crf', '23', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-ac', '2', '-movflags',
        '+faststart', '-threads', '2', *extras, '/r/out.mp4',
    ]  # fmt: skip
    assert vs_ffmpeg.phone_hevc('/r/in.webm', '/r/out.mov', 2) == [
        *base, '-i', '/r/in.webm', '-map', '0:v:0', '-map', '0:a:0?', '-vf', scale, '-c:v', 'libx265', '-preset',
        'fast', '-crf', '26', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1', '-x265-params', 'log-level=error', '-c:a',
        'aac', '-b:a', '128k', '-ac', '2', '-movflags', '+faststart', '-threads', '2', *extras, '/r/out.mov',
    ]  # fmt: skip
    assert vs_ffmpeg.rot90('/r/a.mp4', '/r/b.mp4') == [
        *base,
        '-display_rotation',
        '90',
        '-i',
        '/r/a.mp4',
        '-c',
        'copy',
        *extras,
        '/r/b.mp4',
    ]
    assert vs_ffmpeg.fps60('/r/a.mp4', '/r/b.mp4', 2) == [
        *base, '-i', '/r/a.mp4', '-map', '0:v:0', '-map', '0:a:0?', '-vf', 'fps=60', '-c:v', 'libx264', '-preset',
        'medium', '-crf', '23', '-pix_fmt', 'yuv420p', '-c:a', 'copy', '-movflags', '+faststart', '-threads', '2',
        *extras, '/r/b.mp4',
    ]  # fmt: skip


def _builders() -> list[tuple[str, Callable[..., list[str]]]]:
    return [
        (name, fn)
        for name, fn in inspect.getmembers(vs_ffmpeg, inspect.isfunction)
        if fn.__module__ == vs_ffmpeg.__name__
        and inspect.signature(fn).return_annotation == 'list[str]'
    ]


def _dummy(name: str, annotation: str) -> object:
    if name == 'encoder':
        return 'libsvtav1'
    return {'str': '/r/x', 'float': 1.0, 'int': 2, 'tuple[float, float]': (1.0, 2.0)}[annotation]


def test_every_builder_drops_the_source_chapters_and_data_streams_after_its_last_input() -> None:
    builders = _builders()
    assert len(builders) >= 13
    for name, fn in builders:
        params = inspect.signature(fn).parameters.values()
        args = fn(*[_dummy(p.name, str(p.annotation)) for p in params])
        last_input = max(i for i, a in enumerate(args) if a == '-i')
        assert args[:5] == vs_ffmpeg.BASE, name
        assert '-map_chapters' not in vs_ffmpeg.BASE
        assert '-dn' not in vs_ffmpeg.BASE
        assert args[args.index('-map_chapters') + 1] == '-1', name
        assert args.index('-map_chapters') > last_input + 1, name
        assert args.index('-dn') > last_input + 1, name


def test_the_av1_uhd_and_hdr_arguments() -> None:
    av1 = vs_ffmpeg.av1_1080p('/r/t.mov', 30.0, 20.0, '/r/o.mp4', 'libsvtav1', 2)
    assert av1[5:11] == ['-ss', '30', '-t', '20', '-i', '/r/t.mov']
    assert av1[av1.index('-c:v') : av1.index('-c:v') + 6] == [
        '-c:v',
        'libsvtav1',
        '-crf',
        '35',
        '-preset',
        '8',
    ]
    uhd = vs_ffmpeg.uhd4k('/r/t.mov', 60.0, 10.0, '/r/o.mp4', 2)
    assert 'scale=3840:2160:flags=lanczos' in uhd
    assert '-an' in uhd
    hdr = vs_ffmpeg.hdr10_excerpt('/r/m.mp4', 60.0, 60.0, '/r/o.mp4', 2)
    assert hdr[5:11] == ['-ss', '60', '-t', '60', '-i', '/r/m.mp4']
    for pair in (
        ['-pix_fmt', 'yuv420p10le'],
        ['-color_trc', 'smpte2084'],
        ['-colorspace', 'bt2020nc'],
        ['-tag:v', 'hvc1'],
    ):
        assert pair[0] in hdr
        assert hdr[hdr.index(pair[0]) + 1] == pair[1]
    assert 'hdr10=1' in hdr[hdr.index('-x265-params') + 1]
    assert 'max-cll=1000,400' in hdr[hdr.index('-x265-params') + 1]


def test_the_burned_in_string_uses_a_text_file_and_a_timed_enable() -> None:
    args = vs_ffmpeg.burned_text('/r/a.mp4', '/r/t.txt', '/f/Font.ttf', (2.0, 7.0), '/r/o.mp4', 2)
    vf = args[args.index('-vf') + 1]
    assert vf == (
        'drawtext=fontfile=/f/Font.ttf:textfile=/r/t.txt:expansion=none:fontsize=h/12:fontcolor=white:box=1:'
        "boxcolor=black@0.6:boxborderw=12:x=(w-text_w)/2:y=h-2*th:enable='between(t,2,7)'"
    )
    assert ':text=' not in vf


def test_the_caption_and_speech_arguments() -> None:
    emb = vs_ffmpeg.mov_text('/r/f.mov', 100.0, 60.0, '/r/c.srt', '/r/o.mp4', 2)
    assert emb[5:11] == ['-ss', '100', '-t', '60', '-i', '/r/f.mov']
    assert emb[11:13] == ['-i', '/r/c.srt']
    assert emb[emb.index('-c:s') + 1] == 'mov_text'
    assert emb[emb.index('1:0') - 1] == '-map'
    side = vs_ffmpeg.sidecar_video('/r/f.mov', 100.0, 60.0, '/r/o.mp4', 2)
    assert '-c:s' not in side
    sp = vs_ffmpeg.speech('/r/c.webm', '/r/u.flac', '/r/o.mp4', 2)
    assert sp[5:9] == ['-stream_loop', '-1', '-i', '/r/c.webm']
    assert '-shortest' in sp
    assert sp[sp.index('1:a:0') - 1] == '-map'


def test_the_planted_strings_are_thirty_distinct_and_free_of_filter_characters() -> None:
    assert len(vs_ffmpeg.PLANTED_STRINGS) == 30 == len(set(vs_ffmpeg.PLANTED_STRINGS))
    assert all(not set(s) & set("':\\%,;[]") for s in vs_ffmpeg.PLANTED_STRINGS)


def _commons_files(n: int = 160) -> list[dict[str, Any]]:
    files = [
        _entry(id=f'cv_{i:03d}', path=f'commons/cv_{i:03d}.webm', licence='CC0-1.0' if i < 35 else 'CC-BY-4.0',
               facts={'video_codec': 'vp9', 'width': 1280, 'height': 720, 'duration_s': 30.0})
        for i in range(n)
    ]  # fmt: skip
    files.append(
        _entry(
            id='tos_720p',
            path='films/tos.mov',
            source_id='tos',
            facts={'video_codec': 'h264', 'width': 1920, 'height': 1080, 'duration_s': 734.0},
        )
    )
    files += [
        _entry(id=f'netflix_{n}', path=f'netflix/{n}.mp4', source_id='netflix')
        for n in ('meridian', 'chimera')
    ]
    files += [
        _entry(id=f'ls_{i}', path=f'librispeech/{i}.flac', kind='audio', source_id='librispeech', facts={}, transcript=f'words {i}')
        for i in range(30)
    ]  # fmt: skip
    return files


def _films() -> dict[str, list[vs_derive.Cue]]:
    cues = [vs_derive.Cue(float(t), t + 2.0, f'cue {t}') for t in range(0, 700, 6)]
    return {'tos': cues, 'sintel': cues}


def _planner() -> vs_derive.DerivePlanner:
    files = [
        *_commons_files(),
        _entry(id='sintel_1080p', path='films/sintel.mkv', source_id='sintel'),
    ]
    return vs_derive.DerivePlanner(
        files, Path('/r'), encoder='libsvtav1', threads=2, font='/f.ttf', films=_films()
    )


def test_a_second_derive_does_not_cut_the_hdr_excerpts_again() -> None:
    """The excerpts of a first run share the source id; a rerun plans jobs for the sources only."""
    first = _planner()
    done = _entry(
        id='d_hdr_netflix_chimera', path='derived/hdr10/netflix_chimera.mp4', kind='derived',
        source_id='netflix', derive={'op': 'hdr10_excerpt', 'args': []},
    )  # fmt: skip
    again = vs_derive.DerivePlanner(
        [*first.by_id.values(), done], Path('/r'), encoder='libsvtav1', threads=2, font='/f.ttf', films=_films()
    )  # fmt: skip
    assert [j.id for j in again.hdr()] == ['d_hdr_netflix_chimera', 'd_hdr_netflix_meridian']


def test_the_job_list_has_the_card_s_counts() -> None:
    plan = _planner()
    stage_one = plan.stage_one()
    count = {op: sum(1 for j in stage_one if j.op == op) for op in {j.op for j in stage_one}}
    assert count['phone_h264'] == 160
    assert count['phone_hevc'] == 60
    assert count['av1_1080p'] == 10
    assert count['uhd4k'] == 10
    assert count['hdr10_excerpt'] == 2
    assert count['mov_text'] == 20
    assert count['sidecar_video'] == 20
    assert count['speech'] == 30
    stage_two = plan.stage_two([j.id for j in stage_one if j.op == 'phone_h264'])
    count2 = {op: sum(1 for j in stage_two if j.op == op) for op in {j.op for j in stage_two}}
    assert count2 == {'rot90': 20, 'fps60': 10, 'text_h264': 30}
    assert len({j.id for j in [*stage_one, *stage_two]}) == len(stage_one) + len(stage_two)
    assert len({j.rel for j in [*stage_one, *stage_two]}) == len(stage_one) + len(stage_two)


def test_the_speech_clips_are_cc0_first_and_the_jobs_are_deterministic() -> None:
    speech_jobs = _planner().speech_jobs()
    assert [j.inputs[0] for j in speech_jobs][:30] == [f'cv_{i:03d}' for i in range(30)]
    assert [j.id for j in _planner().stage_one()] == [j.id for j in _planner().stage_one()]
    assert all(j.meta['transcript'].startswith('words ') for j in speech_jobs)


def test_text_jobs_record_their_planted_spans_and_caption_jobs_their_cues() -> None:
    plan = _planner()
    phone = [j.id for j in plan.phone() if j.op == 'phone_h264']
    text = plan.stage_two(phone)
    text_jobs = [j for j in text if j.op == 'text_h264']
    spans = {j.meta['text_spans'][0]['text'] for j in text_jobs}
    assert spans == set(vs_ffmpeg.PLANTED_STRINGS)
    assert all(
        j.support and next(iter(j.support.values())) == j.meta['text_spans'][0]['text']
        for j in text_jobs
    )
    cap = next(j for j in plan.captions() if j.op == 'mov_text')
    assert cap.meta['captions']
    assert cap.meta['caption_track'] == 'embedded'
    srt = next(iter(cap.support.values()))
    assert [c.text for c in vs_derive.parse_srt(srt)] == [c['text'] for c in cap.meta['captions']]
    sides = [j for j in plan.captions() if j.op == 'sidecar_video']
    assert {j.sidecar[0].rsplit('.', 1)[1] for j in sides if j.sidecar} == {'srt', 'vtt'}


def test_a_sparse_film_gives_what_it_has_and_the_dense_one_fills_the_rest() -> None:
    sparse = [
        vs_derive.Cue(100.0 * k + d, 100.0 * k + d + 2.0, f'fr {k} {d}')
        for k in range(7)
        for d in (0, 4, 8)
    ]
    dense = [vs_derive.Cue(float(t), t + 2.0, f'cue {t}') for t in range(0, 700, 6)]
    assert len(vs_derive.pick_windows(sparse, 20, vs_derive.CAPTION_WINDOW_S)) == 7
    assert len(vs_derive.pick_windows(dense, 33, vs_derive.CAPTION_WINDOW_S)) == 33
    planner = _planner()
    planner.films = {'tos': dense, 'sintel': sparse}
    jobs = planner.captions()
    emb = [j for j in jobs if j.op == 'mov_text']
    side = [j for j in jobs if j.op == 'sidecar_video']
    assert (len(emb), len(side)) == (20, 20)
    for film, total in (('sintel', 7), ('tos', 33)):
        mine = [j for j in jobs if f'_{film}_' in j.id]
        assert len(mine) == total
        assert any(j.op == 'mov_text' for j in mine)
        assert any(j.op == 'sidecar_video' for j in mine)
    assert len({j.id for j in jobs}) == 40 == len({j.rel for j in jobs})
    assert {j.sidecar[0].rsplit('.', 1)[1] for j in side if j.sidecar} == {'srt', 'vtt'}


def test_a_film_with_too_few_caption_windows_stops() -> None:
    planner = _planner()
    planner.films = {'tos': [vs_derive.Cue(1.0, 2.0, 'only')], 'sintel': planner.films['sintel']}
    with pytest.raises(FetchError, match='caption windows'):
        planner.captions()


def test_the_manifest_args_are_portable() -> None:
    assert vs_derive.portable(['-i', '/nas/set/a.mp4', 'x'], Path('/nas/set')) == [
        '-i',
        '$ROOT/a.mp4',
        'x',
    ]


# --- crafted videos ---------------------------------------------------------------------------------------


def _box(kind: str, payload: bytes) -> bytes:
    return (8 + len(payload)).to_bytes(4, 'big') + kind.encode() + payload


def _synthetic_mp4() -> bytes:
    """A tiny version 0 file with the boxes the patches touch: one track, one sample entry, 3 samples."""
    mvhd = _box(
        'mvhd',
        bytes(4) + bytes(8) + (1000).to_bytes(4, 'big') + (2000).to_bytes(4, 'big') + bytes(80),
    )
    tkhd = _box('tkhd', bytes(4) + bytes(8) + (1).to_bytes(4, 'big') + bytes(4) + (2000).to_bytes(4, 'big')
                + bytes(8 + 2 + 2 + 2 + 2 + 36) + (640 << 16).to_bytes(4, 'big') + (360 << 16).to_bytes(4, 'big'))  # fmt: skip
    mdhd = _box(
        'mdhd',
        bytes(4) + bytes(8) + (30000).to_bytes(4, 'big') + (60000).to_bytes(4, 'big') + bytes(4),
    )
    entry = _box(
        'avc1',
        bytes(6)
        + (1).to_bytes(2, 'big')
        + bytes(16)
        + (640).to_bytes(2, 'big')
        + (360).to_bytes(2, 'big')
        + bytes(50),
    )
    stsd = _box('stsd', bytes(4) + (1).to_bytes(4, 'big') + entry)
    stsz = _box(
        'stsz',
        bytes(4)
        + bytes(4)
        + (3).to_bytes(4, 'big')
        + b''.join(n.to_bytes(4, 'big') for n in (100, 200, 300)),
    )
    stco = _box('stco', bytes(4) + (1).to_bytes(4, 'big') + (48).to_bytes(4, 'big'))
    stbl = _box('stbl', stsd + stsz + stco)
    moov = _box('moov', mvhd + _box('trak', tkhd + _box('mdia', mdhd + _box('minf', stbl))))
    return _box('ftyp', b'isom' + bytes(4) + b'isom') + _box('mdat', bytes(600)) + moov


def test_the_synthetic_file_is_read_back_by_the_box_walker() -> None:
    data = _synthetic_mp4()
    assert [k for k, *_ in vs_crafted.iter_boxes(data)] == ['ftyp', 'mdat', 'moov']
    facts = vs_crafted.crafted_facts(data)
    assert facts['has_moov']
    assert (facts['width'], facts['height']) == (640, 360)
    assert facts['duration_s'] == 2.0
    assert facts['first_sample_size'] == 100
    assert facts['first_chunk_offset'] == 48


@pytest.mark.parametrize('case', sorted(vs_crafted.CRAFTED_VIDEOS))
def test_each_crafted_case_shows_its_property_and_the_base_does_not(case: str) -> None:
    base = _synthetic_mp4()
    assert not vs_crafted.crafted_holds(case, base)
    crafted = vs_crafted.craft_video(case, base)
    assert vs_crafted.crafted_holds(case, crafted)
    assert crafted != base


def test_the_patches_change_only_the_named_fields() -> None:
    base = _synthetic_mp4()
    big = vs_crafted.craft_video('frame_20000_square', base)
    assert len(big) == len(base)
    assert vs_crafted.crafted_facts(big)['width'] == 20000
    long = vs_crafted.crafted_facts(vs_crafted.craft_video('duration_seven_hours', base))
    assert long['duration_s'] == 7 * 3600
    assert (
        vs_crafted.crafted_facts(vs_crafted.craft_video('sample_size_2gib', base))[
            'first_sample_size'
        ]
        == 0x80000000
    )
    cut = vs_crafted.craft_video('truncated_moov', base)
    assert len(cut) < len(base)
    assert vs_crafted.craft_video('no_moov', base).count(b'moov') == 0


def test_the_refusal_code_of_every_crafted_video_is_a_wire_code() -> None:
    assert set(vs_crafted.CRAFTED_VIDEOS.values()) <= set(vs_core.VIDEO_REFUSALS)
    assert len(vs_crafted.CRAFTED_VIDEOS) == 8
    assert vs_crafted.CRAFTED_VIDEOS['frame_20000_square'] == 'video_too_large'
    assert vs_crafted.CRAFTED_VIDEOS['duration_seven_hours'] == 'video_too_long'


def test_an_unknown_case_and_a_64_bit_file_are_refused() -> None:
    with pytest.raises(FetchError, match='unknown crafted case'):
        vs_crafted.craft_video('nope', _synthetic_mp4())
    data = bytearray(_synthetic_mp4())
    mvhd = vs_crafted.find_box(bytes(data), ('moov', 'mvhd'))
    assert mvhd is not None
    data[mvhd[0] + mvhd[2]] = 1
    with pytest.raises(FetchError, match='version 0'):
        vs_crafted.craft_video('duration_zero', bytes(data))


# --- motion and Live Photo files ----------------------------------------------------------------------------


def test_the_motion_plan_is_the_cards_counts() -> None:
    plan = vs_crafted.motion_plan()
    good = [p for p in plan if p[1] is None and p[0].startswith('good')]
    assert len(good) == 30
    assert len({p[0] for p in plan}) == len(plan)
    crafted = {p[1] for p in plan if p[1]}
    assert crafted == set(vs_crafted.MOTION_CASE_REFUSAL)
    assert {
        'length_past_the_file',
        'micro_offset_past_the_file',
    } <= crafted  # Immich v3.4's case, both forms


def test_the_first_twenty_names_are_what_chapter_9_writes() -> None:
    from scripts.bench import _eval_sets_media as media

    want = [f'good{i:02d}MP.jpg' for i in range(media.MOTION_GOOD)]
    want += [f'bad_{c}MP.jpg' for c in media.CRAFTED] + ['bad_padding_past_the_endMP.jpg']
    assert [p[0] for p in vs_crafted.motion_plan()[:20]] == want
    assert all(p[3] == 'make' for p in vs_crafted.motion_plan()[:20])
    assert set(media.CRAFTED) <= set(vs_crafted.MOTION_CASE_REFUSAL)


def test_every_motion_refusal_is_a_code_of_the_product() -> None:
    assert set(vs_crafted.MOTION_CASE_REFUSAL.values()) <= set(vs_core.MOTION_REFUSALS)
    assert vs_crafted.micro_offset(None, 77) == 77
    assert vs_crafted.micro_offset('micro_offset_zero', 77) == 0
    assert vs_crafted.micro_offset('micro_offset_past_the_file', 77) == vs_crafted.MICRO_PAST_FILE


def test_the_older_packet_names_the_offset_and_the_flag() -> None:
    packet = vs_crafted.legacy_packet(1234)
    assert 'GCamera:MicroVideoOffset="1234"' in packet
    assert 'GCamera:MicroVideo="1"' in packet


def test_the_apple_note_holds_one_ascii_entry_at_the_documented_offset() -> None:
    cid = '11111111-2222-3333-4444-555555555555'
    note = vs_crafted.apple_makernote(cid)
    assert note.startswith(b'Apple iOS\x00\x00\x01MM')
    assert int.from_bytes(note[14:16], 'big') == 1
    tag, kind, count, offset = (
        int.from_bytes(note[16 + i : 16 + i + n], 'big')
        for i, n in ((0, 2), (2, 2), (4, 4), (8, 4))
    )
    assert (tag, kind, count) == (0x11, 2, len(cid) + 1)
    assert note[offset : offset + count] == cid.encode() + b'\x00'


def test_live_identifiers_are_stable_unique_uppercase_uuids() -> None:
    ids = vs_crafted.live_ids(50)
    assert ids == vs_crafted.live_ids(50)
    assert len(set(ids)) == 50
    assert all(i == i.upper() and len(i) == 36 for i in ids)


def test_the_exiftool_commands_write_the_documented_tags() -> None:
    assert vs_crafted.exiftool_clip_args('exiftool', '/r/a.MOV', 'ID') == [
        'exiftool',
        '-overwrite_original',
        '-Keys:ContentIdentifier=ID',
        '/r/a.MOV',
    ]
    still = vs_crafted.exiftool_still_args('exiftool', '/r/a.JPG', '/r/n.bin')
    assert '-MakerNotes<=/r/n.bin' in still
    assert '-Make=Apple' in still
    assert '-m' in still, (
        'a Commons still with a minor IFD fault must not stop the derive (IMG_0020, 1 Dec 2026)'
    )


def test_the_derive_plan_adds_the_motion_and_live_clips() -> None:
    jobs = _planner().stage_one()
    assert sum(j.op == 'motion_clip' for j in jobs) == 30
    assert sum(j.op == 'live_clip' for j in jobs) == 40
    live = next(j for j in jobs if j.op == 'live_clip')
    assert live.rel.endswith('.mov')
    assert '-tag:v' in live.args
    assert live.args[live.args.index('-tag:v') + 1] == 'hvc1'


# --- judged truth ----------------------------------------------------------------------------------------


def test_there_are_at_least_sixty_moment_queries_from_the_categories() -> None:
    queries = vs_truth.build_moment_queries()
    assert len(queries) >= vs_truth.MIN_MOMENT_QUERIES
    assert len({q['query_id'] for q in queries}) == len(queries)
    assert len({q['text'] for q in queries}) == len(queries)
    assert {q['category'] for q in queries} == set(vs_fetch.CLIP_CATEGORIES)
    assert all(set(q['labels']) <= set(vs_truth.LABEL_VOCAB) and q['labels'] for q in queries)
    assert vs_truth.build_moment_queries() == queries


def test_the_frame_extraction_is_one_frame_every_two_seconds() -> None:
    args = vs_truth.frame_args('/r/a.webm', '/w/%05d.jpg')
    assert args[args.index('-vf') + 1] == 'fps=1/2,scale=640:-2'
    assert args[-1] == '/w/%05d.jpg'


def test_only_originals_that_may_carry_truth_are_judged() -> None:
    files = [
        _entry(id='cv_1'), _entry(id='gp', path='g.mp4', source_id='gopro', truth_ok=False, licence='Apache-2.0', licence_basis='repo'),
        _entry(id='d1', path='d.mp4', kind='derived'), _entry(id='jf', path='j.mp4', source_id='jellyfin'),
        _entry(id='tos', path='t.mov', source_id='tos'),
    ]  # fmt: skip
    assert [e['id'] for e in vs_truth.truth_subjects(files)] == ['cv_1', 'tos']


def _answer(judge: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {'schema': vs_truth.TRUTH_SCHEMA, 'subject': 'cv_1', 'judge': judge,
            'frames': [{'t_s': 2.0 * i, **row} for i, row in enumerate(rows)]}  # fmt: skip


def _sheet(n: int) -> dict[str, Any]:
    return vs_truth.sheet_for(_entry(id='cv_1'), [f'{i:05d}.jpg' for i in range(1, n + 1)])


def test_an_answer_is_checked_against_its_sheet() -> None:
    sheet = _sheet(2)
    good = _answer(
        'a',
        [
            {'labels': ['dog'], 'people': [], 'text': []},
            {'labels': ['dog'], 'people': ['A'], 'text': ['EXIT']},
        ],
    )
    assert vs_truth.answer_errors(good, sheet) == []
    short = _answer('a', [{'labels': ['dog'], 'people': [], 'text': []}])
    assert any('cover' in e for e in vs_truth.answer_errors(short, sheet))
    wild = _answer(
        'a',
        [
            {'labels': ['unicorn'], 'people': [], 'text': []},
            {'labels': [], 'people': [], 'text': []},
        ],
    )
    assert any('vocabulary' in e for e in vs_truth.answer_errors(wild, sheet))


def test_two_judges_and_an_adjudicator_fold_into_confirmed_adjudicated_and_open_frames() -> None:
    row = {'labels': ['dog', 'beach'], 'people': ['A'], 'text': []}
    one = _answer(
        'a',
        [
            row,
            row,
            {'labels': ['dog'], 'people': [], 'text': []},
            {'labels': ['cat'], 'people': [], 'text': []},
        ],
    )
    two = _answer(
        'b',
        [
            row,
            {**row, 'labels': ['dog']},
            {'labels': ['cat'], 'people': [], 'text': []},
            {'labels': ['cat'], 'people': [], 'text': []},
        ],
    )
    third = _answer(
        'c',
        [
            row,
            row,
            {'labels': ['dog'], 'people': [], 'text': []},
            {'labels': ['cat'], 'people': [], 'text': []},
        ],
    )
    third['frames'] = third['frames'][1:3]
    frames = vs_truth.fold_judges(one, two, third)
    assert [f['status'] for f in frames] == ['confirmed', 'adjudicated', 'adjudicated', 'confirmed']
    open_frames = vs_truth.fold_judges(one, two, None)
    assert [f['status'] for f in open_frames] == ['confirmed', 'open', 'open', 'confirmed']


def test_runs_of_settled_frames_become_spans_and_open_frames_are_left_out() -> None:
    frames = [
        {'status': 'confirmed', 't_s': 0.0, 'labels': ['dog'], 'people': ['A'], 'text': []},
        {'status': 'confirmed', 't_s': 2.0, 'labels': ['dog'], 'people': ['A'], 'text': ['EXIT 14']},
        {'status': 'open', 't_s': 4.0, 'labels': ['dog'], 'people': ['A'], 'text': []},
        {'status': 'adjudicated', 't_s': 6.0, 'labels': ['dog'], 'people': ['A'], 'text': []},
    ]  # fmt: skip
    doc = vs_truth.truth_doc('cv_1', frames)
    assert doc['open_frames'] == 1
    assert doc['label_spans'] == [
        {'value': 'dog', 'start_s': 0.0, 'end_s': 4.0}, {'value': 'dog', 'start_s': 6.0, 'end_s': 8.0},
    ]  # fmt: skip
    assert doc['text_spans'] == [{'value': 'EXIT 14', 'start_s': 2.0, 'end_s': 4.0}]
    assert doc['same_person_pairs'] == [
        {'person': 'A', 'a_s': 0.0, 'b_s': 2.0},
        {'person': 'A', 'a_s': 2.0, 'b_s': 6.0},
    ]
    assert vs_truth.truth_errors(doc) == []


def test_the_truth_schema_rejects_a_missing_key_a_bad_status_and_a_backwards_span() -> None:
    doc = vs_truth.truth_doc(
        'cv_1', [{'status': 'confirmed', 't_s': 0.0, 'labels': ['dog'], 'people': [], 'text': []}]
    )
    assert vs_truth.truth_errors(doc) == []
    broken = {k: val for k, val in doc.items() if k != 'subject'}
    assert any('subject' in e for e in vs_truth.truth_errors(broken))
    assert any(
        'status' in e
        for e in vs_truth.truth_errors({**doc, 'frames': [{'status': 'maybe', 't_s': 0.0}]})
    )
    assert any(
        'forward' in e
        for e in vs_truth.truth_errors(
            {**doc, 'text_spans': [{'value': 'x', 'start_s': 4.0, 'end_s': 2.0}]}
        )
    )


def test_a_moment_query_gets_the_spans_where_every_label_is_settled() -> None:
    frames = [
        {'status': 'confirmed', 't_s': 0.0, 'labels': ['dog', 'beach'], 'people': [], 'text': []},
        {'status': 'confirmed', 't_s': 2.0, 'labels': ['dog', 'beach', 'running'], 'people': [], 'text': []},
        {'status': 'confirmed', 't_s': 4.0, 'labels': ['dog'], 'people': [], 'text': []},
        {'status': 'open', 't_s': 6.0, 'labels': ['dog', 'beach'], 'people': [], 'text': []},
    ]  # fmt: skip
    queries = [{'query_id': 'q1', 'text': 'a dog on a beach', 'labels': ['dog', 'beach']}]
    got = vs_truth.moment_truth(queries, [vs_truth.truth_doc('cv_1', frames)])
    assert got['queries'][0]['spans'] == [{'subject': 'cv_1', 'start_s': 0.0, 'end_s': 4.0}]


def _live(group: str, same: bool, collision: bool) -> list[dict[str, Any]]:
    still = _entry(
        id=f'{group}_s',
        path=f'live/{group}.JPG',
        kind='live_still',
        live_group=group,
        stem_collision=collision,
        content_identifier='A',
    )
    clip = _entry(
        id=f'{group}_c',
        path=f'live/{group}.MOV',
        kind='live_clip',
        live_group=group,
        stem_collision=collision,
        content_identifier='A' if same else 'B',
    )
    return [still, clip]


def test_live_pairs_share_an_identifier_and_collisions_do_not() -> None:
    files = [
        *(e for i in range(30) for e in _live(f'IMG_{i:04d}', True, False)),
        *(e for i in range(30, 40) for e in _live(f'IMG_{i:04d}', False, True)),
    ]  # fmt: skip
    assert vs_verify.live_pairing_errors(files) == []
    bad = [*files[:-2], *_live('IMG_0039', True, True)]
    assert any('IMG_0039' in e for e in vs_verify.live_pairing_errors(bad))
    assert any('Live pairs' in e for e in vs_verify.live_pairing_errors(files[:-20]))


def test_the_coverage_check_names_every_short_count() -> None:
    errors = vs_verify.coverage_errors(_doc(), 'all')
    assert any('Commons clips' in e for e in errors)
    for op in vs_verify.DERIVE_MINIMA:
        assert any(e.startswith(f'{op}:') for e in errors)
    assert any('video_crafted' in e for e in errors)
    assert any('crafted case length_zero' in e for e in errors)
    assert vs_verify.coverage_errors(_doc(), 'fetch') == ['only 0 Commons clips, 150 are needed']


def test_a_crafted_file_that_lost_its_property_is_found_on_disk(tmp_path: Path) -> None:
    (tmp_path / 'crafted').mkdir()
    (tmp_path / 'crafted/not_a_video.mp4').write_bytes(_synthetic_mp4())
    entry = _entry(
        id='c1',
        path='crafted/not_a_video.mp4',
        kind='video_crafted',
        facts={},
        expected_refusal='video_unreadable',
        case='not_a_video',
    )
    assert any('not_a_video' in e for e in vs_verify.crafted_disk_errors(_doc(entry), tmp_path))
    (tmp_path / 'crafted/not_a_video.mp4').write_bytes(
        vs_crafted.craft_video('not_a_video', _synthetic_mp4())
    )
    assert vs_verify.crafted_disk_errors(_doc(entry), tmp_path) == []


def test_the_truth_commands_and_the_stages_are_on_the_command_line() -> None:
    parser = v.build_parser()
    assert parser.parse_args(['--truth-prepare']).truth_prepare
    assert parser.parse_args(['--truth-collect']).truth_collect
    assert parser.parse_args(['--verify', '--stage', 'fetch']).stage == 'fetch'
    with pytest.raises(SystemExit):
        parser.parse_args(['--fetch', '--derive'])


# --- the file-handling commands, on tiny folders --------------------------------------------------------


def test_truth_collect_folds_the_answers_on_disk(tmp_path: Path) -> None:
    import argparse
    import json

    root = tmp_path / 'data'
    (root / 'truth/sheets').mkdir(parents=True)
    (root / 'truth/answers').mkdir(parents=True)
    sheet = _sheet(3)
    (root / 'truth/sheets/cv_1.json').write_text(json.dumps(sheet))
    row = {'labels': ['dog', 'beach'], 'people': ['A'], 'text': []}
    for judge in ('judge_a', 'judge_b'):
        answer = _answer(judge, [row, row, {'labels': ['dog'], 'people': [], 'text': ['EXIT 14']}])
        (root / f'truth/answers/cv_1.{judge}.json').write_text(json.dumps(answer))
    (root / 'truth/sheets/cv_2.json').write_text(json.dumps({**_sheet(1), 'subject': 'cv_2'}))
    manifest = tmp_path / 'm.json'
    queries = [{'query_id': 'qx', 'text': 'a dog on a beach', 'labels': ['dog', 'beach']}]
    vs_core.save_manifest(manifest, {**_doc(), 'moment_queries': queries})
    args = argparse.Namespace(manifest=manifest, data_root=root)
    assert vs_truth.cmd_truth_collect(args) == 0
    truth = json.loads((root / 'truth/cv_1.json').read_text())
    assert vs_truth.truth_errors(truth) == []
    assert truth['open_frames'] == 0
    assert truth['text_spans'] == [{'value': 'EXIT 14', 'start_s': 4.0, 'end_s': 6.0}]
    moments = json.loads((root / 'truth/moment_truth.json').read_text())
    assert moments['queries'][0]['spans'] == [{'subject': 'cv_1', 'start_s': 0.0, 'end_s': 4.0}]
    saved = vs_core.load_manifest(manifest)
    assert saved['truth']['judged'] == 1
    assert saved['truth']['unjudged'] == 1
    assert set(saved['truth']['files']) == {'truth/cv_1.json', 'truth/moment_truth.json'}


def test_truth_collect_refuses_an_answer_outside_the_vocabulary(tmp_path: Path) -> None:
    import argparse
    import json

    root = tmp_path / 'data'
    (root / 'truth/sheets').mkdir(parents=True)
    (root / 'truth/answers').mkdir(parents=True)
    (root / 'truth/sheets/cv_1.json').write_text(json.dumps(_sheet(1)))
    wild = _answer('judge_a', [{'labels': ['unicorn'], 'people': [], 'text': []}])
    for judge in ('judge_a', 'judge_b'):
        (root / f'truth/answers/cv_1.{judge}.json').write_text(json.dumps({**wild, 'judge': judge}))
    manifest = tmp_path / 'm.json'
    vs_core.save_manifest(manifest, _doc())
    with pytest.raises(FetchError, match='not valid'):
        vs_truth.cmd_truth_collect(argparse.Namespace(manifest=manifest, data_root=root))


def test_librispeech_utterances_are_picked_by_length_and_extracted(tmp_path: Path) -> None:
    import io
    import tarfile

    long_text = ' '.join(['word'] * 30)
    members = {
        'LibriSpeech/test-clean/1/2/1-2.trans.txt': '\n'.join(f'1-2-{i:04d} {long_text}' for i in range(40)) + '\n1-2-9999 short\n',
        **{f'LibriSpeech/test-clean/1/2/1-2-{i:04d}.flac': f'flac{i}' for i in range(40)},
    }  # fmt: skip
    archive = tmp_path / 'test-clean.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for name, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    entries = vs_fetch.extract_librispeech(archive, tmp_path / 'data', seed=14)
    assert len(entries) == vs_fetch.LIBRI_CLIPS
    assert all(e['kind'] == 'audio' and e['transcript'] == long_text for e in entries)
    assert all((tmp_path / 'data' / e['path']).read_bytes().startswith(b'flac') for e in entries)
    assert not any('9999' in e['id'] for e in entries)
    assert {e['licence'] for e in entries} == {'CC-BY-4.0'}


def test_the_transfer_is_read_when_the_colour_group_ends_with_the_scan_type() -> None:
    banner = (
        "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'h.mp4':\n  Duration: 00:00:02.00, start: 0.0, bitrate: 9 kb/s\n"
        '  Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668), yuv420p10le(tv, bt2020nc/bt2020/smpte2084, '
        'progressive), 1920x1080, 30 fps\n'
        '  Stream #0:2[0x3](eng): Subtitle: mov_text (tx3g / 0x67337874), 0 kb/s (default)\n'
    )
    facts = vs_core.parse_ffmpeg_info(banner)
    assert facts['transfer'] == 'smpte2084'
    assert facts['subtitle_codec'] == 'mov_text'


def test_a_fetch_writes_the_manifest_the_attribution_and_the_sample_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import argparse
    import hashlib

    clip = _planned('cv_9', 12)
    clip.extra = {'category': 'Videos of dogs'}
    archive = _planned('librispeech_test_clean', 5)
    archive.source_id, archive.rel, archive.extra = (
        'librispeech',
        'librispeech/test-clean.tar.gz',
        {'archive': True},
    )
    monkeypatch.setattr(
        vs_fetch, 'build_plan', lambda doc, overrides: ([clip, archive], ['netflix_sparks: no mp4'])
    )

    def fake_download(url: str, dest: Path, **kw: Any) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'x' * (12 if dest.suffix == '.webm' else 5))
        return dest

    monkeypatch.setattr(vs_fetch, 'download', fake_download)
    monkeypatch.setattr(vs_fetch, 'COMMONS_PAUSE_S', 0)
    monkeypatch.setattr(vs_fetch, 'extract_librispeech', lambda *a, **k: [])
    monkeypatch.setattr(vs_fetch, 'link_existing', lambda *a, **k: [])
    monkeypatch.setattr(
        vs_fetch,
        'probe_facts',
        lambda ffmpeg, path: {'video_codec': 'vp9', 'width': 8, 'height': 8, 'duration_s': 12.0},
    )
    monkeypatch.setattr(vs_fetch, 'ffmpeg_version', lambda ffmpeg: 'ffmpeg version test')
    manifest = tmp_path / 'm.json'
    args = argparse.Namespace(
        manifest=manifest, data_root=tmp_path / 'data', existing_root=tmp_path, max_bytes=1000,
        plan_only=False, ffmpeg='ffmpeg', override_url=[],
    )  # fmt: skip
    assert vs_fetch.cmd_fetch(args) == 0
    doc = vs_core.load_manifest(manifest)
    assert [e['id'] for e in doc['files']] == ['cv_9']
    assert doc['files'][0]['sha256'] == hashlib.sha256(b'x' * 12).hexdigest()
    assert doc['skipped'] == ['netflix_sparks: no mp4']
    assert doc['tools']['ffmpeg'] == 'ffmpeg version test'
    assert any('NAS' in n for n in doc['notes'])
    assert vs_core.validate_manifest(doc) == []
    assert not (tmp_path / 'data/librispeech/test-clean.tar.gz').exists()
    assert 'CC-BY-4.0' in (tmp_path / 'data/ATTRIBUTION.txt').read_text()


def test_a_short_film_still_gives_twenty_caption_windows_by_overlapping_more() -> None:
    """Tears of Steel (12 minutes) gave 11 half-overlapping windows on 1 Dec 2026; quarter steps give 20."""
    from scripts.datasets._video_set_v_derive import CAPTION_WINDOW_S, Cue, pick_windows

    cues = [Cue(start_s=float(t), end_s=float(t) + 2.0, text=f'line {t}') for t in range(0, 360, 3)]
    starts = pick_windows(cues, 20, CAPTION_WINDOW_S)
    assert len(starts) == 20
    assert starts == sorted(starts)


def _after(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_the_burn_in_clips_are_closed_gop_open_gop_and_variable_frame_rate_encodes() -> None:
    dash = vs_ffmpeg.dashcam_h264('/r/s.mkv', 60.0, 600.0, '/r/d.mp4', 2)
    assert dash[5:11] == ['-ss', '60', '-t', '600', '-i', '/r/s.mkv']
    for flag, value in (
        ('-profile:v', 'main'), ('-bf', '0'), ('-g', '60'), ('-keyint_min', '60'), ('-sc_threshold', '0'),
        ('-x264-params', 'open-gop=0'), ('-c:a', 'aac'), ('-pix_fmt', 'yuv420p'),
    ):  # fmt: skip
        assert _after(dash, flag) == value, flag
    assert 'pad=1920:1080' in _after(dash, '-vf')
    assert _after(dash, '-vf').endswith('fps=30')
    open_gop = vs_ffmpeg.open_gop_h264('/r/s.mkv', 120.0, 20.0, '/r/o.mp4', 2)
    assert _after(open_gop, '-x264-params') == 'open-gop=1'
    assert _after(open_gop, '-bf') == '3'
    vfr = vs_ffmpeg.vfr_h264('/r/s.mkv', 150.0, 20.0, '/r/v.mp4', 2)
    assert _after(vfr, '-fps_mode') == 'passthrough'
    assert "select='not(eq(mod(n,7),3))'" in _after(vfr, '-vf')


def test_the_planner_derives_the_four_burn_in_clips_from_the_film(tmp_path: Path) -> None:
    film = {'id': 'sintel_1080p', 'source_id': 'blender', 'kind': 'source', 'path': 'films/sintel.mkv',
            'facts': {'duration_s': 888.0}}  # fmt: skip
    planner = vs_derive.DerivePlanner(
        [film], tmp_path, encoder='libsvtav1', threads=2, font='/f.ttf', films={}
    )
    jobs = {j.op: j for j in planner.burn_clips()}
    assert set(jobs) == {'dashcam_h264', 'dashcam_h264_long', 'open_gop_h264', 'vfr_h264'}
    assert jobs['dashcam_h264'].rel == 'derived/burn/dashcam_h264.mp4'
    assert jobs['dashcam_h264'].args[7:9] == ['-t', '60']
    assert jobs['dashcam_h264_long'].args[7:9] == ['-t', '600']
    assert all(j.inputs == ['sintel_1080p'] for j in jobs.values())
    assert all(j.args[-1] == str(tmp_path / j.rel) for j in jobs.values())
