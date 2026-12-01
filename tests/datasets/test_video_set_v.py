"""Tests for scripts/datasets/video_set_v.py (chapter 14, lane DV14).

Offline: no download, no ffmpeg, no ExifTool. The fetch is driven through a monkeypatched downloader, the
derive and crafted-file builders are checked as pure functions (argument lists, patched bytes), and the
manifest and truth schemas are validated on small documents.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, get_args

import pytest

from scripts.datasets import video_set_v as v
from src.schemas.curation.library_video_analysis import VideoRefusal


if TYPE_CHECKING:
    from pathlib import Path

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
    return {'schema': v.SCHEMA, 'set': 'video_set_v', 'tools': {}, 'files': list(entries)}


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
    assert v.licence_id(text) == want
    assert v.is_allowed_licence(want)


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
    with pytest.raises(v.LicenceRefusedError):
        v.licence_id(text)


def test_apache_is_allowed_only_on_the_repository_basis() -> None:
    assert v.is_allowed_licence('Apache-2.0')
    bad = _entry(licence='Apache-2.0', licence_basis='page')
    assert any('repo' in e for e in v.validate_manifest(_doc(bad)))


# --- manifest schema ------------------------------------------------------------------------------------


def test_a_valid_manifest_has_no_errors() -> None:
    assert v.validate_manifest(_doc(_entry())) == []


@pytest.mark.parametrize('missing', sorted(v.REQUIRED_KEYS))
def test_every_required_key_is_checked(missing: str) -> None:
    entry = _entry()
    del entry[missing]
    assert any(missing in e for e in v.validate_manifest(_doc(entry)))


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
    assert any(word in e for e in v.validate_manifest(_doc(_entry(**over))))


def test_duplicate_ids_and_paths_are_refused() -> None:
    errors = v.validate_manifest(_doc(_entry(), _entry()))
    assert any('duplicate id' in e for e in errors)
    assert any('duplicate path' in e for e in errors)


def test_a_derived_file_must_name_an_existing_source_and_its_operation() -> None:
    derived = _entry(id='d1', path='derived/d1.mp4', kind='derived', derived_from=['nope'])
    errors = v.validate_manifest(_doc(_entry(), derived))
    assert any('derived_from' in e for e in errors)
    assert any('derive' in e for e in errors)
    derived.update(derived_from=['cv_1'], derive={'op': 'phone_h264', 'args': ['-i']})
    assert v.validate_manifest(_doc(_entry(), derived)) == []


def test_repository_licensed_files_never_carry_truth() -> None:
    gopro = _entry(licence='Apache-2.0', licence_basis='repo', truth_ok=True)
    assert any('truth_ok' in e for e in v.validate_manifest(_doc(gopro)))
    gopro['truth_ok'] = False
    assert v.validate_manifest(_doc(gopro)) == []
    assert v.SOURCES['gopro'].truth_ok is False
    assert v.SOURCES['gopro'].basis == 'repo'


def test_a_crafted_file_needs_a_known_refusal_code() -> None:
    crafted = _entry(
        id='x1', path='crafted/x1.mp4', kind='video_crafted', facts={}, expected_refusal='nope'
    )
    assert any('expected_refusal' in e for e in v.validate_manifest(_doc(crafted)))
    crafted['expected_refusal'] = 'video_unreadable'
    assert v.validate_manifest(_doc(crafted)) == []


def test_every_source_licence_is_on_the_allow_list() -> None:
    for source in v.SOURCES.values():
        assert v.is_allowed_licence(source.licence), source.id
        assert source.author, source.id


# --- sizes, budget, plan --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('text', 'want'), [('500', 500), ('2K', 2048), ('3M', 3 * 1024**2), ('30G', 30 * 1024**3)]
)
def test_a_size_with_a_suffix_is_read(text: str, want: int) -> None:
    assert v.parse_size(text) == want


def test_a_bad_size_is_refused() -> None:
    with pytest.raises(ValueError, match='size'):
        v.parse_size('lots')


def _planned(pid: str, size: int | None) -> v.Planned:
    return v.Planned(
        id=pid, source_id='commons', url=f'https://example.invalid/{pid}', rel=f'commons/{pid}.webm',
        kind='source', size=size, licence='CC-BY-4.0', licence_text='CC BY 4.0', author='A', basis='page',
        truth_ok=True,
    )  # fmt: skip


def test_the_budget_refuses_a_plan_above_it_and_an_unknown_size() -> None:
    items = [_planned('a', 600), _planned('b', 500)]
    assert v.check_budget(items, 1100) == 1100
    with pytest.raises(v.BudgetExceededError, match='1100'):
        v.check_budget(items, 1099)
    with pytest.raises(v.FetchError, match='no size'):
        v.check_budget([*items, _planned('c', None)], 10**9)


def test_the_plan_prints_its_total_by_source(capsys: pytest.CaptureFixture[str]) -> None:
    v.print_plan([_planned('a', 600), _planned('b', 500)], 2000)
    out = capsys.readouterr().out
    assert 'commons' in out
    assert '1100' in out
    assert '2000' in out


def test_nothing_is_downloaded_when_the_plan_is_over_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(v, 'download', lambda *a, **k: calls.append(str(a)))
    with pytest.raises(v.BudgetExceededError):
        v.download_plan([_planned('a', 600)], tmp_path, max_bytes=100)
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

    monkeypatch.setattr(v, 'download', fake)
    got = v.download_plan([_planned('a', 10)], tmp_path, max_bytes=100)
    assert seen['max_bytes'] == 10 + v.SIZE_SLACK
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
    got = v.commons_clip(_page(), category='Dogs')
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
        _page(size=v.MAX_CLIP_BYTES + 1),
        _page(user=''),
    ],
)
def test_a_clip_that_fails_a_bar_is_dropped(page: dict[str, Any]) -> None:
    assert v.commons_clip(page, category='Dogs') is None


def test_the_clip_selection_is_seeded_balanced_and_sorted() -> None:
    pool = [
        {'id': f'cv_{i}', 'category': 'A' if i % 3 else 'B', 'page_id': i} for i in range(1, 61)
    ]  # fmt: skip
    one = v.select_clips(pool, 30, seed=14)
    two = v.select_clips(list(reversed(pool)), 30, seed=14)
    assert [c['id'] for c in one] == [c['id'] for c in two]
    assert len(one) == 30
    assert {c['category'] for c in one} == {'A', 'B'}


def test_a_category_set_short_of_the_minimum_stops_with_the_count() -> None:
    with pytest.raises(v.FetchError, match=r'\b12\b.*\b150\b'):
        v.require_clip_count([{'id': str(i)} for i in range(12)], 150)


def test_the_s3_listing_is_parsed() -> None:
    xml = (
        '<ListBucketResult><IsTruncated>true</IsTruncated><NextContinuationToken>tok</NextContinuationToken>'
        '<Contents><Key>sparks/a.mp4</Key><Size>12</Size></Contents>'
        '<Contents><Key>sparks/b.tif</Key><Size>5</Size></Contents></ListBucketResult>'
    )
    keys, token = v.parse_s3_listing(xml)
    assert keys == [('sparks/a.mp4', 12), ('sparks/b.tif', 5)]
    assert token == 'tok'
    assert v.parse_s3_listing(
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
    facts = v.parse_ffmpeg_info(FFMPEG_INFO)
    assert facts == {
        'container': 'mov,mp4,m4a,3gp,3g2,mj2', 'duration_s': 62.5, 'video_codec': 'hevc', 'profile': 'Main 10',
        'codec_tag': 'hvc1', 'pix_fmt': 'yuv420p10le', 'transfer': 'smpte2084', 'width': 1920, 'height': 1080,
        'fps': 59.94, 'rotation_deg': -90.0, 'audio_codec': 'aac', 'audio_rate': 48000,
    }  # fmt: skip


def test_a_file_with_no_video_stream_has_no_video_facts() -> None:
    facts = v.parse_ffmpeg_info(
        "Input #0, flac, from 'a.flac':\n  Duration: 00:00:12.00, bitrate: 5 kb/s\n"
    )
    assert 'video_codec' not in facts
    assert facts['duration_s'] == 12.0


def test_the_video_refusal_codes_are_the_wire_models() -> None:
    assert set(v.VIDEO_REFUSALS) == set(get_args(VideoRefusal))


def test_the_manifest_survives_a_round_trip(tmp_path: Path) -> None:
    doc = _doc(_entry())
    path = tmp_path / 'm.json'
    v.save_manifest(path, doc)
    again = v.load_manifest(path)
    assert again == doc
    assert copy.deepcopy(again) == doc


# --- data root, sample, verify, existing clips ----------------------------------------------------------


def test_the_data_folder_comes_from_the_option_or_the_environment_never_from_the_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(v.DATA_ROOT_ENV, raising=False)
    args = v.build_parser().parse_args(['--fetch'])
    assert args.data_root is None
    assert args.max_bytes == v.DEFAULT_MAX_BYTES
    with pytest.raises(v.FetchError, match='data folder'):
        v.require_root(args)
    monkeypatch.setenv(v.DATA_ROOT_ENV, '/from/env')
    assert v.build_parser().parse_args(['--verify']).data_root.as_posix() == '/from/env'
    args = v.build_parser().parse_args(['--fetch', '--data-root', '/x', '--max-bytes', '2G'])
    assert (args.data_root.as_posix(), args.max_bytes) == ('/x', 2 * 1024**3)
    with pytest.raises(v.FetchError, match='old public clips'):
        v.require_root(args)


def _files() -> list[dict[str, Any]]:
    derived = [
        _entry(id=f'p{i}', path=f'd/p{i}.mp4', kind='derived', size=1000 * (i + 1),
               derive={'op': 'phone_h264', 'args': []}, derived_from=['x'])
        for i in range(4)
    ]  # fmt: skip
    return [_entry(id='ex_jellyfin_1080p_avc_3M', size=100, path='e/a.mp4'), *derived]


def test_the_sample_follows_the_fixed_list_and_never_passes_its_budget() -> None:
    assert v.select_sample(_files(), 10_000) == ['ex_jellyfin_1080p_avc_3M', 'p0', 'p1', 'p2']
    got = v.select_sample(_files(), 2_000)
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
    assert [p.name for p in v.copy_sample(root, dest, doc, 1000)] == ['a.mp4']
    entry['sha256'] = SHA
    with pytest.raises(v.FetchError, match='sha256'):
        v.copy_sample(root, tmp_path / 'again', doc, 1000)


def test_verify_finds_a_missing_a_short_and_a_changed_file(tmp_path: Path) -> None:
    import hashlib

    (tmp_path / 'commons').mkdir()
    good = b'abc'
    (tmp_path / 'commons/cv_1.webm').write_bytes(good)
    ok = _entry(size=3, sha256=hashlib.sha256(good).hexdigest())
    assert v.verify(_doc(ok), tmp_path, quick=False) == []
    assert any(
        'missing' in e
        for e in v.verify(_doc(_entry(id='cv_2', path='commons/cv_2.webm')), tmp_path, quick=True)
    )
    assert any('size' in e for e in v.verify(_doc({**ok, 'size': 9}), tmp_path, quick=True))
    assert any('sha256' in e for e in v.verify(_doc({**ok, 'sha256': SHA}), tmp_path, quick=False))


def test_only_the_card_s_public_clips_are_linked_never_other_repositories(tmp_path: Path) -> None:
    rows = [
        {'file': 'jellyfin_1080p_avc_3M.mp4'}, {'file': 'derived_hevc_hev1_1080p.mp4'},
        {'file': 'gpmf/gpmf-parser__hero8.mp4'}, {'file': 'gpmf/GoProX__GL012297_lrv.mp4'},
        {'file': 'gpmf/hf-uk-road-dashcam__x.mp4'}, {'file': 'private/x.mp4'},
    ]  # fmt: skip
    import json

    (tmp_path / 'video_testset').mkdir()
    (tmp_path / 'video_testset' / 'MANIFEST.json').write_text(json.dumps(rows))
    assert [r['file'] for r in v.existing_rows(tmp_path)] == [
        'jellyfin_1080p_avc_3M.mp4', 'derived_hevc_hev1_1080p.mp4', 'gpmf/gpmf-parser__hero8.mp4',
    ]  # fmt: skip
    assert (
        v.existing_source(rows[2], tmp_path)
        .as_posix()
        .endswith('video_testset/gpmf/gpmf-parser__hero8.mp4')
    )
    assert (
        v.existing_source(rows[0], tmp_path)
        .as_posix()
        .endswith('video_testset_public/jellyfin_1080p_avc_3M.mp4')
    )


def test_the_manifest_notes_record_the_coordinator_decision() -> None:
    assert any('NAS' in n and 'sample' in n for n in v.NOTES)
