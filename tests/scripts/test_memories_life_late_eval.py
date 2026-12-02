"""The chapter 8 memories evaluation kit, row ``late`` (lane EK8): held-back photos reach albums, memories and
suggestions. The fakes are in ``life_eval_fakes.py``, the fixtures in ``conftest.py``."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import (
    _eval_api,
    _eval_life_data as data,
    library_eval_memories as mem,
    library_eval_memories_life as life,
    memories_placed_truth as pt,
)
from tests.scripts.life_eval_fakes import LateStack, Stack, by_bar


if TYPE_CHECKING:
    from pathlib import Path


def _late(stack: LateStack, work: Path, truth: pt.Truth | None = None) -> dict[str, dict[str, Any]]:
    run = life.prepare_run(stack, work, str(work), (2, 4), {})
    run.truth = truth
    life.row_albums(run)
    return by_bar(life.row_late(run))


def test_a_library_that_takes_late_photos_well_passes_every_late_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    rows = _late(fake, work)
    assert {r['verdict'] for r in rows.values()} == {'pass'}, {
        b: (r['k'], r['n'], r['verdict']) for b, r in rows.items()
    }
    assert rows[life.LATE_IN_ALBUM.name]['rate'] == 1.0
    assert rows[life.LATE_SAVED.name]['n'] == life.SAVED_MEMORIES
    assert rows[life.LATE_SUGGESTION.name]['n'] == data.ALL_LATE_SERIES


def test_a_draft_after_the_first_build_fails_the_drafts_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.draft = True
    assert _late(fake, work)[life.LATE_DRAFTS.name]['verdict'] == 'fail'


def _late_photos(fake: LateStack) -> list[dict[str, Any]]:
    """The eligible held-back photos of the series that have an album and an event memory."""
    return [
        p
        for p in fake.photos
        if p['group'] == 'late'
        and data.eligible(p)
        and p['series'] not in fake.plan['all_late']
        and p['series'] not in fake.plan['private']
        and p['series'] % 2 == 0
    ]


def _a_late_photo(fake: LateStack, big: bool = True) -> dict[str, Any]:
    """An eligible held-back photo of a series that has an album and (big) an event memory."""
    return next(p for p in _late_photos(fake) if (p['series'] % 2 == 0) == big)


def _miss(fake: LateStack, count: int) -> list[dict[str, Any]]:
    """Drop ``count`` eligible late photos from their albums."""
    gone = _late_photos(fake)[:count]
    fake.late_missing_from_album = {fake._id(p['file']) for p in gone}
    return gone


def _over_the_recall_bar(fake: LateStack) -> int:
    """Misses that put the late row under the albums' recall bar: one more than its share of the eligible photos."""
    return int((1 - life.ALBUM_RECALL.point) * len(_late_photos(fake))) + 2


def test_the_late_row_uses_the_albums_recall_bar() -> None:
    bar = life.LATE_IN_ALBUM
    assert (bar.point, bar.bound, bar.side) == (
        life.ALBUM_RECALL.point,
        life.ALBUM_RECALL.bound,
        'lower',
    )


def test_a_late_photo_missing_from_its_album_is_a_suspect_and_a_few_misses_pass_the_bar(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    late = _miss(fake, 1)[0]
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    row = life.row_late(run)[1]
    assert row['verdict'] == 'pass'
    assert run.suspects == [pt.Suspect(fake._id(late['file']), late['file'], pt.UTILITY, 1)]


def test_a_late_photo_missing_from_its_album_is_unverified_until_the_judge_rules_on_it(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    _miss(fake, _over_the_recall_bar(fake))
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    row = life.row_late(run)[1]
    assert row['verdict'] == 'unverified'
    assert 'no verified truth for' in row['reason']


@pytest.mark.parametrize(
    ('question', 'ruling', 'verdict'),
    [
        (pt.UTILITY, True, 'pass'),
        (pt.UTILITY, False, 'fail'),
        (pt.EXCLUDED, 'face', 'pass'),
        (pt.EXCLUDED, 'absent', 'fail'),
    ],
)
def test_the_judged_truth_decides_whether_a_missing_late_photo_leaves_the_expected_set(
    late_stack: tuple[LateStack, Path], question: str, ruling: object, verdict: str
) -> None:
    fake, work = late_stack
    gone = _miss(fake, _over_the_recall_bar(fake))
    if question == pt.EXCLUDED:
        fake.flagged = {
            fake._id(p['file']) for p in gone
        }  # the judge sees them on the excluded sheet
    truth = {(p['file'], question): ruling for p in gone}
    rows = _late(fake, work, truth=truth)  # type: ignore[arg-type]
    assert rows[life.LATE_IN_ALBUM.name]['verdict'] == verdict


def test_an_entry_with_no_suggestion_after_the_events_run_fails_the_suggestion_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.suggest = False
    assert _late(fake, work)[life.LATE_SUGGESTION.name]['verdict'] == 'fail'


def test_a_late_photo_is_counted_when_the_memory_holds_it_or_offers_it_as_a_candidate(
    late_stack: tuple[LateStack, Path],
) -> None:
    """A memory holds 24 photos by design: the late photos past its cap are candidates, not members."""
    fake, work = late_stack
    fake.member_cap = 24
    rows = _late(fake, work)
    assert rows[life.LATE_IN_MEMORY.name]['verdict'] == 'pass', rows[life.LATE_IN_MEMORY.name]
    assert rows[life.LATE_SAVED.name]['verdict'] == 'pass', rows[life.LATE_SAVED.name]


def test_a_late_photo_the_memory_neither_holds_nor_offers_fails_the_counted_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.late_missing_from_album = {
        fake._id(p['file']) for p in fake.photos if p['group'] == 'late'
    }
    rows = _late(fake, work)
    assert rows[life.LATE_IN_MEMORY.name]['verdict'] == 'fail'


def test_the_photos_added_to_the_saved_memories_are_unflagged_and_differ_from_one_to_another(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    first = {  # the photos the old pick took: the first eligible one of series 0 and of series 1
        next(
            fake._id(p['file'])
            for p in fake.photos
            if p['series'] == k and p['group'] == 'base' and data.eligible(p)
        )
        for k in (0, 1)
    }
    fake.flagged = set(first)
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    tracked = life.track_memories(run, life.listing(fake, '/library/memories'))
    added = [t['added'] for t in tracked['saved']]
    assert len(added) == life.SAVED_MEMORIES
    assert len(set(added)) == len(added)
    assert not set(added) & first


def test_an_add_the_product_filters_stops_the_row_with_a_message(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.add_ignored = True
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    with pytest.raises(SystemExit, match='did not register'):
        life.row_late(run)


def test_a_late_photo_the_product_flags_is_not_counted_in_a_saved_memorys_new_photos(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.flagged = {fake._id(_a_late_photo(fake)['file'])}
    rows = _late(fake, work)
    assert rows[life.LATE_SAVED.name]['verdict'] == 'pass', rows[life.LATE_SAVED.name]
    assert rows[life.LATE_IN_MEMORY.name]['verdict'] == 'pass'


def _saved_series(fake: LateStack) -> int:
    """The series of a memory the row saves (the first event memories with an eligible late photo) that keeps
    an eligible late photo when the test relabels one of them."""
    return next(
        k
        for k in sorted(fake.entries)
        if len([p for p in fake.photos if p['series'] == k]) >= mem.EVENT_PHOTOS
        and sum(p['series'] == k and p['group'] == 'late' and data.eligible(p) for p in fake.photos)
        >= 2
    )


def _relabel(fake: LateStack, work: Path, photo: dict[str, Any], **fields: Any) -> None:
    """Change the manifest labels of a photo for the fake stack and for the run's copy of the manifest."""
    path = work / 'life_manifest.json'
    stored = json.loads(path.read_text())
    for p in (photo, *(q for q in stored['photos'] if q['file'] == photo['file'])):
        p.update(fields)
    path.write_text(json.dumps(stored))


def test_a_saved_memory_is_kept_when_it_counts_the_late_photos_the_product_counts(
    late_stack: tuple[LateStack, Path],
) -> None:
    """Kept 9 and Kept 5 of the gate: the manifest called a no-face photo excluded and the product kept a
    false keep-out marked, so the manifest's count and the product's differ without the product being wrong."""
    fake, work = late_stack
    k = _saved_series(fake)
    late = [
        p for p in fake.photos if p['series'] == k and p['group'] == 'late' and data.eligible(p)
    ]
    counted_by_product, marked = late[0], late[1]
    _relabel(
        fake, work, counted_by_product, excluded=True
    )  # the manifest keeps it out, the product counts it
    fake.counted_extra = {fake._id(counted_by_product['file'])}
    fake.marked = {fake._id(marked['file'])}  # the manifest keeps it, the product marks it
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    rows = by_bar(life.row_late(run))
    assert rows[life.LATE_SAVED.name]['verdict'] == 'pass', rows[life.LATE_SAVED.name]
    assert (
        pt.Suspect(fake._id(counted_by_product['file']), counted_by_product['file'], pt.EXCLUDED, 1)
        in run.suspects
    )
    assert fake._id(marked['file']) not in {s.image_id for s in run.suspects}


def test_a_saved_memory_that_counts_a_manifest_utility_photo_sends_it_to_the_judge(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    k = _saved_series(fake)
    late = next(
        p for p in fake.photos if p['series'] == k and p['group'] == 'late' and data.eligible(p)
    )
    _relabel(fake, work, late, kind='utility')
    fake.counted_extra = {fake._id(late['file'])}
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    rows = by_bar(life.row_late(run))
    assert rows[life.LATE_SAVED.name]['verdict'] == 'pass'
    assert pt.Suspect(fake._id(late['file']), late['file'], pt.UTILITY, 1) in run.suspects


def test_a_saved_memory_whose_new_count_is_not_the_products_fails_the_saved_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    k = _saved_series(fake)
    late = next(
        p for p in fake.photos if p['series'] == k and p['group'] == 'late' and data.eligible(p)
    )
    fake.marked = {
        fake._id(late['file'])
    }  # the candidates mark it, yet the product still counts it as new
    original = fake._rebuild

    def count_marked(mid: str) -> None:
        original(mid)
        if fake.memories[mid]['k'] == k and fake.memories[mid]['state'] == 'saved':
            fake.memories[mid]['n_new'] += 1

    fake._rebuild = count_marked  # type: ignore[method-assign]
    assert _late(fake, work)[life.LATE_SAVED.name]['verdict'] == 'fail'


def test_a_saved_memory_that_a_refresh_does_not_fill_fails_the_saved_row(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    fake.refresh_does_nothing = True
    assert _late(fake, work)[life.LATE_SAVED.name]['verdict'] == 'fail'


def test_late_photos_already_ingested_refuse_the_row_with_exit_8(
    late_stack: tuple[LateStack, Path],
) -> None:
    fake, work = late_stack
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    next(p for p in run.photos if p['group'] == 'late')['image_id'] = 'x'
    with pytest.raises(SystemExit) as exit_info:
        life.row_late(run)
    assert exit_info.value.code == 8


class BuildingLateStack(LateStack):
    """The late stack whose product builds meanings after the ingest: late photos reach the albums only once it ends."""

    def __init__(self, work: Path, polls: int) -> None:
        super().__init__(work)
        self.polls_left = polls

    def _build_status(self) -> str:
        running = self.polls_left > 0
        self.polls_left -= 1
        return 'running' if running else 'completed'

    def _album(self, k: int) -> set[str]:
        held = super()._album(k)
        if self.polls_left > 0:
            return held - self._late_ids()
        return held


def test_the_late_row_waits_for_the_meanings_build_before_it_checks_the_albums(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    fake = BuildingLateStack(stack[1], polls=3)
    rows = _late(fake, stack[1])
    assert {r['verdict'] for r in rows.values()} == {'pass'}


def test_a_meanings_build_that_never_ends_reads_absent_timeout_not_pass(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    monkeypatch.setattr(life, 'JOB_TIMEOUT', 0)
    fake = BuildingLateStack(stack[1], polls=10**6)
    rows = _late(fake, stack[1])
    assert rows[life.LATE_IN_ALBUM.name]['reason'] == 'timeout'
    assert all(r['verdict'] != 'pass' for b, r in rows.items() if b != life.LATE_DRAFTS.name)
    for r in rows.values():
        life.print_row(r)
    assert f'{life.LATE_IN_ALBUM.name}: absent (timeout)' in capsys.readouterr().out
    assert fake.polls_left < 10**6  # no build was started by the row


def test_no_meanings_build_after_the_ingest_reads_absent_timeout_for_every_late_bar_after_drafts(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    monkeypatch.setattr(life, 'JOB_TIMEOUT', 0)
    fake = LateStack(stack[1])
    fake.builds_after_ingest = False
    rows = _late(fake, stack[1])
    assert {b for b, r in rows.items() if r.get('reason') == 'timeout'} == {
        b.name for b in life.ROW_BARS['late'][1:]
    }


def test_a_meanings_build_that_started_during_the_ingest_is_not_the_build_waited_for(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slot build that ended before the last late photos were stored saw only some of them."""
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    monkeypatch.setattr(life, 'JOB_TIMEOUT', 0)
    fake = LateStack(stack[1])
    fake.build_after_end = False
    rows = _late(fake, stack[1])
    assert {b for b, r in rows.items() if r.get('reason') == 'timeout'} == {
        b.name for b in life.ROW_BARS['late'][1:]
    }


@pytest.mark.parametrize(
    ('jobs', 'waited_for'),
    [
        ([('completed', '2026-12-01T11:20:00+00:00')], False),  # started before the ingest ended
        ([('completed', '2026-12-01T11:40:00Z')], True),
        ([('completed', '2026-12-01T11:40:00+00:00'), ('queued', None)], False),
        (
            [('completed', '2026-12-01T11:40:00+00:00'), ('running', '2026-12-01T11:45:00+00:00')],
            False,
        ),
        ([('queued', None)], False),
    ],
)
def test_the_wait_wants_a_finished_build_that_started_after_the_ingest_and_nothing_queued_or_running(
    jobs: list[tuple[str, str | None]], waited_for: bool
) -> None:
    class Jobs:
        def get(self, path: str, **params: Any) -> Any:
            assert (path, params['kind']) == ('/jobs', 'library_meanings_build')
            return {
                'items': [
                    {'id': str(i), 'status': s, 'started_at': t} for i, (s, t) in enumerate(jobs)
                ]
            }

    since = datetime(2026, 12, 1, 11, 30, tzinfo=UTC)
    assert life.wait_meanings_built(Jobs(), since, 0) is waited_for


def test_a_build_that_ends_before_the_memory_checks_is_waited_for_again(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    fake = LateStack(stack[1])
    waits: list[int] = []
    real = life.wait_meanings_built
    monkeypatch.setattr(
        life,
        'wait_meanings_built',
        lambda *a: waits.append(1) or real(*a),  # type: ignore[func-returns-value]
    )
    _late(fake, stack[1])
    assert len(waits) == 2


class BusyLateStack(LateStack):
    """The late stack whose first events rebuild meets the product's own events job (409 job_busy)."""

    def __init__(self, work: Path, busy_answers: int) -> None:
        super().__init__(work)
        self.busy_left = busy_answers

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/events/rebuild' and self.busy_left:
            self.busy_left -= 1
            request = httpx.Request('POST', 'http://stack' + path)
            response = httpx.Response(409, json={'detail': 'job_busy'}, request=request)
            raise httpx.HTTPStatusError('busy', request=request, response=response)
        return super().post(path, body)


def test_a_late_row_waits_out_the_product_started_events_job_and_still_passes(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    fake = BusyLateStack(stack[1], busy_answers=2)
    rows = _late(fake, stack[1])
    assert fake.busy_left == 0
    assert {r['verdict'] for r in rows.values()} == {'pass'}


def test_a_late_row_whose_events_job_stays_busy_refuses_naming_the_route(
    stack: tuple[Stack, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(_eval_api.time, 'sleep', lambda _s: None)
    work = stack[1]
    fake = BusyLateStack(work, busy_answers=0)
    run = life.prepare_run(fake, work, str(work), (2, 4), {})
    life.row_albums(run)
    fake.busy_left = 10**6
    monkeypatch.setattr(
        life, 'run_job', lambda api, path, body, _t: _eval_api.run_job(api, path, body, 0)
    )
    with pytest.raises(SystemExit) as exit_info:
        life.row_late(run)
    assert exit_info.value.code == 8
    assert 'POST /library/events/rebuild stayed busy' in capsys.readouterr().err
