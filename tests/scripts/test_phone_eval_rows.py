"""Rows ``feed`` and ``exclusion`` of the chapter 16 kit, the CLI and the bar registry (lane EK16).

Each fake world below is hand-built; the bugs the rows must catch are switches on the stand-in server.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _phone_api as api,
    _phone_kit as kit_mod,
    _phone_rows_android as android_rows,
    _phone_rows_device as device_rows,
    _phone_rows_hdr as hdr_rows,
    _phone_rows_hints as hints_rows,
    _phone_rows_shared as shared_rows,
    _phone_rows_sync as sync_rows,
    _phone_rows_upload as upload_rows,
    _phone_store as store_mod,
    phone_eval,
)
from tests.scripts._phone_fakes_library import FakeLibrary


if TYPE_CHECKING:
    from scripts.bench._eval_api import Bar


def relaxed(row: str, **over: int) -> dict[str, Bar]:
    """The row's registered bars with a smaller minimum, so a hand-built world can be scored."""
    return {b.name: replace(b, min_photos=over.get(b.name, 1)) for b in phone_eval.ROW_BARS[row]}


def make_kit(server: FakeLibrary, tmp_path: Path, **options: Any) -> kit_mod.Kit:
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    return kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, options, timeout=5)


def by_bar(verdicts: list[dict[str, Any]]) -> dict[str, str]:
    return {v['bar']: v['verdict'] for v in verdicts}


def library(**kw: Any) -> FakeLibrary:
    server = FakeLibrary(**kw)
    server.add_album('trip', [f'img{i:03d}' for i in range(0, 60, 3)])
    return server


# ------------------------------------------------------------------ the registry and the CLI


def test_every_bar_a_row_scores_is_registered_and_every_registered_bar_is_scored() -> None:
    modules = (
        sync_rows,
        upload_rows,
        device_rows,
        android_rows,
        hdr_rows,
        hints_rows,
        shared_rows,
    )
    text = ''.join(Path(str(m.__file__)).read_text() for m in modules)
    used = set(re.findall(r"(?:score|not_measured|score_value)\(\s*bars,\s*'(\w+)'", text))
    registered = {b.name for bars in phone_eval.ROW_BARS.values() for b in bars}
    assert used == registered
    assert set(phone_eval.ROW_BARS) == set(phone_eval.ROWS) == set(phone_eval.ROW_FUNCS)


def test_the_store_comparison_is_judged_on_a_public_set_that_stored_a_file_fewer() -> None:
    """The 2,000-file public set stored 1,999 photos on the gate library (w20): too_few for a bar of 2,000."""
    bar = {b.name: b for b in phone_eval.ROW_BARS['feed']}['feed_store_differences']
    assert bar.min_photos <= phone_eval.PUBLIC_SET_STORED_MIN <= 1_999


def test_a_row_with_no_bar_raises_and_a_bar_is_never_invented() -> None:
    with pytest.raises(kit_mod.UnregisteredBarError):
        phone_eval.BARS.named('not_a_row')
    with pytest.raises(kit_mod.UnregisteredBarError):
        kit_mod.score(phone_eval.BARS.named('feed'), 'feed_made_up', 0, 5)


def test_bars_and_help_list_every_row_with_its_bar(capsys: pytest.CaptureFixture[str]) -> None:
    assert phone_eval.main(['--bars']) == 0
    printed = json.loads(capsys.readouterr().out)['bars']
    assert set(printed) == set(phone_eval.ROWS)
    with pytest.raises(SystemExit):
        phone_eval.main(['--help'])
    helped = capsys.readouterr().out
    for row, bars in phone_eval.ROW_BARS.items():
        assert f'row {row}:' in helped
        assert all(b.name in helped for b in bars)


def test_a_run_writes_its_report_and_a_too_small_library_is_too_few(tmp_path: Path) -> None:
    server = library()
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    code = phone_eval.main(
        [
            '--project',
            'p',
            '--work',
            str(tmp_path / 'w'),
            '--row',
            'feed',
            '--report-dir',
            str(tmp_path / 'r'),
        ],
        http,
    )
    rows = [json.loads(x) for x in (tmp_path / 'r' / 'rows.jsonl').read_text().splitlines()]
    assert code == 3
    assert next(r for r in rows if r['bar'] == 'feed_store_differences')['verdict'] == 'too_few'
    assert 'feed_pruned_checkpoint_reset_once' in (tmp_path / 'r' / 'table.txt').read_text()


def test_a_row_that_raises_a_run_error_is_one_failed_verdict_not_a_crash(tmp_path: Path) -> None:
    server = library()
    server.always_reset = True  # a feed that never settles: the second reset is an error
    kit = make_kit(server, tmp_path)
    out = phone_eval.run_rows(kit, ['feed'])
    assert out[0]['bar'] == 'feed_ran'
    assert out[0]['verdict'] == 'fail'
    assert phone_eval.verdict_code(out) == 1


# ------------------------------------------------------------------ feed


def test_the_feed_row_passes_on_a_correct_feed_and_waits_for_the_prune_command(
    tmp_path: Path,
) -> None:
    kit = make_kit(library(), tmp_path)
    verdicts = sync_rows.row_feed(kit, relaxed('feed'))
    got = by_bar(verdicts)
    assert got.pop('feed_pruned_checkpoint_reset_once') == 'not_measured'
    assert set(got.values()) == {'pass'}, got


def test_the_feed_row_cuts_at_random_lines_and_the_cuts_follow_the_seed(tmp_path: Path) -> None:
    first = sync_rows.row_feed(make_kit(library(), tmp_path), relaxed('feed'))
    again = sync_rows.row_feed(make_kit(library(), tmp_path), relaxed('feed'))
    cuts = next(v for v in first if v['bar'] == 'feed_cut_runs_losing_rows')['cuts']
    assert cuts == next(v for v in again if v['bar'] == 'feed_cut_runs_losing_rows')['cuts']
    assert len(cuts) == sync_rows.CUTS
    assert cuts == sorted(set(cuts))


def test_a_feed_that_forgets_its_checkpoints_fails_the_cut_and_double_ack_bars(
    tmp_path: Path,
) -> None:
    server = library()
    server.ignore_checkpoints = True
    kit = make_kit(server, tmp_path, page_lines=10)
    got = by_bar(sync_rows.row_feed(kit, relaxed('feed')))
    assert got['feed_cut_runs_repeating_after_ack'] == 'fail'
    assert got['feed_double_ack_changes'] == 'fail'


def test_the_double_ack_posts_the_ack_of_every_kind_twice(tmp_path: Path) -> None:
    server = library()
    kit = make_kit(server, tmp_path)
    http, store, device = kit.http, store_mod.PhoneStore(), api.new_device_id()
    http.register(device)
    api.sync_once(http, store, device)
    assert sorted(store.book.seen) == sorted(store_mod.KINDS)
    server.acks_received.clear()
    got = sync_rows.feed_double_ack(relaxed('feed'), http, store, device)
    assert got['verdict'] == 'pass'
    assert got['n'] == len(store_mod.KINDS)
    first, second = server.acks_received[:2]  # the third is the next stream's own completion
    assert first == second
    assert len(first) == len(store_mod.KINDS)


def test_the_floor_case_resets_once_and_fails_when_the_prune_sets_no_floor(tmp_path: Path) -> None:
    ok = library()
    got = by_bar(sync_rows.row_feed(make_kit(ok, tmp_path, prune_cmd='true'), relaxed('feed')))
    assert got['feed_pruned_checkpoint_reset_once'] == 'pass'
    bad = library()
    bad.prune_sets_floor = False
    got = by_bar(sync_rows.row_feed(make_kit(bad, tmp_path, prune_cmd='true'), relaxed('feed')))
    assert got['feed_pruned_checkpoint_reset_once'] == 'fail'


def test_the_floor_case_ages_the_scripted_phones_before_the_prune_when_it_has_a_psql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prune holds its cutoff back to the lowest ack seen within the retention, so the scripted phone that
    acked a moment ago keeps the tombstones above its ack: the row ages the checkpoints of its own phones first."""
    order: list[str] = []

    def fake_psql(command: str, sql: str) -> list[list[str]]:
        order.append(f'sql {command}: {sql}')
        return [['2']]

    monkeypatch.setattr(sync_rows, 'psql', fake_psql)
    monkeypatch.setattr(sync_rows.subprocess, 'run', lambda argv, **kw: order.append(f'run {argv}'))
    kit = make_kit(library(), tmp_path, prune_cmd='prune now', psql_cmd='psql -h db')
    got = sync_rows.feed_floor(kit, relaxed('feed'))
    assert [o.split(':')[0] for o in order] == ['sql psql -h db', "run ['prune', 'now']"]
    sql = order[0]
    assert 'UPDATE phone_sync_checkpoints' in sql
    assert f"'{kit_mod.SCRIPTED_PHONE_NAME}'" in sql
    assert got['aged_checkpoints'] == 2


def test_a_red_store_comparison_names_the_photo_and_the_column_that_differ(tmp_path: Path) -> None:
    server = library()
    server.photos['img001'] = {
        **server.photos['img001'],
        'favourite': True,
    }  # the view moved, no mark did
    row = sync_rows.row_feed(make_kit(server, tmp_path), relaxed('feed'))[0]
    assert row['verdict'] == 'fail'
    assert row['photos_changed'] == {'img001': ['favourite']}
    assert (row['photos_missing'], row['photos_extra']) == ([], [])


def test_the_ahead_case_is_ahead_of_the_counter_however_far_the_horizon_lags(
    tmp_path: Path,
) -> None:
    """The horizon is the oldest running transaction, the counter can be millions of ids further on."""
    server = library()
    server.pinned_horizon = server.xid + 1
    server.xid += 5_000_000
    got = by_bar(sync_rows.row_feed(make_kit(server, tmp_path), relaxed('feed')))
    assert got['feed_ahead_checkpoint_reset_once'] == 'pass'


def test_the_unknown_kind_check_needs_a_422_with_the_served_code(tmp_path: Path) -> None:
    kit = make_kit(library(), tmp_path)
    assert sync_rows.feed_unknown_kind(relaxed('feed'), kit.http)['verdict'] == 'pass'


# ------------------------------------------------------------------ exclusion


def test_the_exclusion_row_passes_when_every_covered_photo_is_withheld_and_comes_back_right(
    tmp_path: Path,
) -> None:
    server = library()
    verdicts = sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion'))
    got = by_bar(verdicts)
    assert set(got.values()) == {'pass'}, got
    held = next(v for v in verdicts if v['bar'] == 'exclusion_held_after_rule')
    assert (
        held['n'] == 6 + 5 + 10 + 10
    )  # the person's photos, 5 newly assigned, 10 hidden, 10 trashed
    assert next(v for v in verdicts if v['bar'] == 'exclusion_stayed_out')['n'] == 20


def test_a_red_exclusion_view_comparison_names_the_photos_that_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = sync_rows.compare_store

    def one_extra(http: Any, store: Any) -> Any:
        found = real(http, store)
        return replace(found, photos=found.photos._replace(extra=['img_planted_extra']))

    monkeypatch.setattr(sync_rows, 'compare_store', one_extra)
    verdicts = sync_rows.row_exclusion(make_kit(library(), tmp_path), relaxed('exclusion'))
    row = next(v for v in verdicts if v['bar'] == 'exclusion_view_differences')
    assert row['verdict'] == 'fail'
    assert row['photos_extra'] == ['img_planted_extra']


def test_a_red_others_changed_names_the_photos_and_the_columns_that_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = sync_rows.read_until_back
    planted: dict[str, Any] = {}

    def alter_one_other(*args: Any, **kw: Any) -> Any:
        held = dict(real(*args, **kw))
        victim = sorted(set(args[3]) - server.person_photos)[-1]
        planted['id'] = victim
        held[victim] = {**held[victim], 'title': 'changed by something else'}
        return held

    monkeypatch.setattr(sync_rows, 'read_until_back', alter_one_other)
    server = library()
    verdicts = sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion'))
    row = next(v for v in verdicts if v['bar'] == 'exclusion_others_changed')
    assert row['verdict'] == 'fail'
    assert row['changed'] == {planted['id']: ['title']}


def test_the_exclusion_row_waits_for_every_photo_the_phone_held_before_except_the_hidden_and_trashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rule sweeps photos beyond the person's own list; they come back with the rest, so the wait names them."""
    real = sync_rows.read_until_back
    waited_for: list[set[str]] = []

    def spy(http: Any, store: Any, device: str, back: set[str], **kw: Any) -> Any:
        waited_for.append(set(back))
        return real(http, store, device, back, **kw)

    monkeypatch.setattr(sync_rows, 'read_until_back', spy)
    server = library()
    sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion'))
    # the person's 6 and the 5 newly assigned, and every other photo but the 20 hidden or trashed ones
    assert waited_for[0] == set(server.photos) - server.hidden - server.trashed
    assert len(waited_for[0]) > 6 + 5


def test_the_exclusion_row_waits_for_the_photos_of_a_deleted_rule_to_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(sync_rows.time, 'sleep', waits.append)
    server = library()
    server.restore_lag = 2
    got = by_bar(sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion')))
    assert set(got.values()) == {'pass'}, got
    assert len(waits) == 2


def test_the_wait_for_the_return_is_bounded_and_a_rule_that_never_returns_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = {'now': 0.0}

    def sleep(seconds: float) -> None:
        clock['now'] += seconds

    monkeypatch.setattr(sync_rows.time, 'sleep', sleep)
    monkeypatch.setattr(sync_rows.time, 'monotonic', lambda: clock['now'])
    server = library()
    server.restore_lag = 10_000
    got = by_bar(sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion')))
    assert got['exclusion_not_returned'] == 'fail'
    assert clock['now'] >= sync_rows.RETURN_WAIT_S


def test_the_exclusion_row_leaves_the_librarys_people_as_it_found_them(tmp_path: Path) -> None:
    """The row confirms free faces into the biggest person to cover more photos; left there they put strangers into a
    real person (finding P15-8: 5 crowd faces of ``person_hide`` photos sat in the ``person_block`` person)."""
    server = library()
    people_before, free_before = set(server.person_photos), dict(server.free_faces)
    sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion'))
    assert server.person_photos == people_before
    assert server.free_faces == free_before


def test_a_phone_media_route_that_serves_bytes_for_a_withheld_photo_fails_the_row(
    tmp_path: Path,
) -> None:
    server = library()
    server.leak_media = True
    got = by_bar(sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion')))
    assert got['exclusion_media_not_withheld'] == 'fail'
    assert got['exclusion_held_after_rule'] == 'pass'


def test_a_feed_that_sends_no_delete_line_for_a_hidden_photo_fails_the_row(tmp_path: Path) -> None:
    server = library()
    server.skip_delete_lines = True
    got = by_bar(sync_rows.row_exclusion(make_kit(server, tmp_path), relaxed('exclusion')))
    assert got['exclusion_delete_lines_missing'] == 'fail'
    assert got['exclusion_held_after_rule'] == 'fail'


def test_the_exclusion_row_waits_for_a_person_and_for_free_faces(tmp_path: Path) -> None:
    nobody = library()
    nobody.has_people = False
    out = sync_rows.row_exclusion(make_kit(nobody, tmp_path), relaxed('exclusion'))
    assert out[0]['verdict'] == 'not_measured'
    few = library(free_faces=2)
    out = sync_rows.row_exclusion(make_kit(few, tmp_path), relaxed('exclusion'))
    assert out[0]['verdict'] == 'not_measured'
    assert 'only 2 photos' in out[0]['reason']


def test_withheld_misses_counts_every_route_that_is_not_a_410_with_the_code() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/original'):
            return httpx.Response(410)  # right status, no served code
        if request.url.path.endswith('/preview'):
            return httpx.Response(200, content=b'x')
        return httpx.Response(410, json={'detail': {'error': 'photo_withheld'}})

    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(answer))
    assert sync_rows.withheld_misses(http, ['a', 'b']) == (4, 6)
