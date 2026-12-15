"""What a library import writes and how a re-run tells a source change from a person's change (offline).

The rule (``src/domain/import_fields.py``): a field is written when its source value differs from the stored
hash, the library does not serve it already, and the live claim that decides it is the import's own or none.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain import claim_builders_library_import as build, import_fields as f
from src.domain.claim_builders_library_meta import place_corrected, text_set, time_corrected
from src.domain.claim_builders_library_photo import archived_set, favourite_set
from src.domain.claim_payloads import CaptureCorrected
from src.domain.claims import Claim, ClaimDraft, commit


ACTOR = build.import_actor('takeout')
AT = dt.datetime(2026, 11, 28, tzinfo=dt.UTC)
UTC_TIME = dt.datetime(2019, 6, 14, 17, 22, 5, tzinfo=dt.UTC)


def wall(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0
) -> dt.datetime:
    """A wall-clock time: no zone."""
    return dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.UTC).replace(tzinfo=None)


WALL = wall(2019, 6, 14, 17, 22, 5)


def _claims(*drafts: ClaimDraft) -> list[Claim]:
    return [commit(d, claim_id=i + 1, at=AT) for i, d in enumerate(drafts)]


def _served_after(plan: f.FieldPlan, served: f.Served) -> f.Served:
    """What the library serves once the plan's claims are in (the fold, reduced to the fields)."""
    fresh = served
    if plan.time is not None:
        offset = plan.time.offset_minutes
        fresh = f.Served(
            plan.time.taken_local,
            None if offset is None else plan.time.taken_local - dt.timedelta(minutes=offset),
            fresh.lat,
            fresh.lon,
            fresh.caption,
            fresh.favourite,
            fresh.archived,
        )
    if plan.place is not None:
        fresh = f.Served(
            fresh.taken_local,
            fresh.taken_utc,
            plan.place[0],
            plan.place[1],
            fresh.caption,
            fresh.favourite,
            fresh.archived,
        )
    return f.Served(
        fresh.taken_local,
        fresh.taken_utc,
        fresh.lat,
        fresh.lon,
        plan.caption if plan.caption is not None else fresh.caption,
        plan.favourite if plan.favourite is not None else fresh.favourite,
        plan.archived if plan.archived is not None else fresh.archived,
    )


TAKEOUT = f.SourceValues(
    taken_utc=UTC_TIME,
    latitude=38.7223,
    longitude=-9.1393,
    description='The first pastel de nata',
    favourite=True,
)
NO_OWNERS = dict.fromkeys((f.TIME, f.PLACE, f.CAPTION, f.FAVOURITE, f.ARCHIVED), f.Owner.NONE)


def test_a_value_hash_is_the_same_for_the_same_value_whatever_the_key_order() -> None:
    assert f.value_hash({'a': 1, 'b': [1, 2]}) == f.value_hash({'b': [1, 2], 'a': 1})
    assert f.value_hash('x') != f.value_hash('y')


@pytest.mark.parametrize(
    ('stored', 'served', 'owner', 'expected'),
    [
        ('h', False, f.Owner.NONE, f.Verdict.SAME),  # the source did not change
        ('h', True, f.Owner.OTHER, f.Verdict.SAME),  # still the same, whoever decides it now
        (None, True, f.Owner.NONE, f.Verdict.SETTLED),  # the library serves it already
        ('old', False, f.Owner.OTHER, f.Verdict.KEPT),  # a person decided since
        ('old', False, f.Owner.IMPORT, f.Verdict.WRITE),  # the import still decides it
        (None, False, f.Owner.NONE, f.Verdict.WRITE),  # a new item
    ],
)
def test_the_verdict_of_one_field(
    stored: str | None, served: bool, owner: f.Owner, expected: f.Verdict
) -> None:
    assert f.verdict(stored, 'h', served=served, owner=owner) is expected


def test_the_owner_of_a_field_is_the_deciding_live_claim_and_a_person_beats_the_import() -> None:
    imported = build.favourite(1, value=True, actor=ACTOR, op_id='op')
    person = favourite_set(1, value=False, op_id='op2')
    claims = _claims(imported)
    assert f.photo_owners(claims, ACTOR)[f.FAVOURITE] is f.Owner.IMPORT
    claims = _claims(
        person, imported
    )  # the person's came first, the import's is newer: rank still decides
    assert f.photo_owners(claims, ACTOR)[f.FAVOURITE] is f.Owner.OTHER
    assert f.photo_owners([], ACTOR)[f.FAVOURITE] is f.Owner.NONE
    assert (
        f.photo_owners(_claims(imported), build.import_actor('immich'))[f.FAVOURITE]
        is f.Owner.OTHER
    )


def test_a_withdrawn_person_claim_gives_the_field_back_to_the_import() -> None:
    from src.domain.claim_builders import withdraw_claim

    imported = build.caption(1, text='a', actor=ACTOR, op_id='op')
    person = text_set(1, caption='mine', op_id='op2')
    claims = _claims(imported, person)
    assert f.photo_owners(claims, ACTOR)[f.CAPTION] is f.Owner.OTHER
    gone = commit(withdraw_claim(claims[1].claim_id, op_id='undo'), claim_id=3, at=AT)
    assert f.photo_owners([*claims, gone], ACTOR)[f.CAPTION] is f.Owner.IMPORT


def test_the_time_of_a_utc_instant_follows_the_offset_the_library_knows() -> None:
    served = f.Served(wall(2019, 6, 14, 19, 0, 0), wall(2019, 6, 14, 17, 0, 0))  # +120
    wish = f.wanted_time(f.SourceValues(taken_utc=UTC_TIME), served)
    assert wish == f.TimeWish(wall(2019, 6, 14, 19, 22, 5), 120)


def test_a_time_the_library_serves_within_a_second_is_not_written() -> None:
    served = f.Served(wall(2019, 6, 14, 19, 22, 5), wall(2019, 6, 14, 17, 22, 5))
    assert f.wanted_time(f.SourceValues(taken_utc=UTC_TIME), served) is False
    off_by_one = f.Served(wall(2019, 6, 14, 19, 22, 6), wall(2019, 6, 14, 17, 22, 6))
    assert f.wanted_time(f.SourceValues(taken_utc=UTC_TIME), off_by_one) is False


def test_a_correction_made_in_google_photos_is_written() -> None:
    served = f.Served(wall(2019, 6, 14, 19, 0, 0), wall(2019, 6, 14, 17, 0, 0))
    moved = f.SourceValues(taken_utc=UTC_TIME + dt.timedelta(days=2))
    wish = f.wanted_time(moved, served)
    assert isinstance(wish, f.TimeWish)
    assert wish.taken_local == wall(2019, 6, 16, 19, 22, 5)


def test_a_file_wall_clock_without_an_offset_is_kept_when_a_time_zone_explains_the_instant() -> (
    None
):
    served = f.Served(wall(2019, 6, 14, 19, 22, 5), None)  # 2 h from UTC: a zone
    assert f.wanted_time(f.SourceValues(taken_utc=UTC_TIME), served) is False


def test_a_file_wall_clock_without_an_offset_loses_to_an_instant_no_zone_explains() -> None:
    served = f.Served(wall(2019, 6, 20, 19, 22, 5), None)  # days apart
    wish = f.wanted_time(f.SourceValues(taken_utc=UTC_TIME), served)
    assert wish == f.TimeWish(WALL, None)
    assert f.floating(wish)


def test_a_photo_with_no_time_gets_the_utc_wall_clock_floating() -> None:
    wish = f.wanted_time(f.SourceValues(taken_utc=UTC_TIME), f.Served())
    assert wish == f.TimeWish(WALL, None)


def test_a_source_local_time_is_taken_as_it_is_with_its_offset() -> None:
    wish = f.wanted_time(f.SourceValues(taken_local=WALL, offset_minutes=60), f.Served())
    assert wish == f.TimeWish(WALL, 60)
    assert f.wanted_time(f.SourceValues(), f.Served()) is None


def test_an_estimated_position_never_replaces_one_the_library_has() -> None:
    served = f.Served(lat=10.0, lon=20.0)
    estimate = f.SourceValues(latitude=38.0, longitude=-9.0, place_is_estimate=True)
    assert f.wanted_place(estimate, served) is False
    assert f.wanted_place(estimate, f.Served()) == (38.0, -9.0)


def test_the_camera_position_replaces_a_far_one_and_not_a_near_one() -> None:
    served = f.Served(lat=38.7223, lon=-9.1393)
    assert f.wanted_place(f.SourceValues(latitude=38.72231, longitude=-9.13931), served) is False
    assert f.wanted_place(f.SourceValues(latitude=41.0, longitude=-8.0), served) == (41.0, -8.0)


def test_a_new_item_writes_every_field_it_has_and_remembers_a_hash_of_each() -> None:
    plan = f.plan_photo(TAKEOUT, {}, f.Served(), NO_OWNERS)
    assert set(plan.written) == {f.TIME, f.PLACE, f.CAPTION, f.FAVOURITE}
    assert plan.time == f.TimeWish(WALL, None)
    assert plan.floating
    assert plan.place == (38.7223, -9.1393, None)
    assert plan.caption == 'The first pastel de nata'
    assert plan.favourite is True
    assert plan.archived is None
    assert set(plan.fields or {}) == {f.TIME, f.PLACE, f.CAPTION, f.FAVOURITE}


def test_a_second_identical_run_writes_nothing() -> None:
    first = f.plan_photo(TAKEOUT, {}, f.Served(), NO_OWNERS)
    owners = {**NO_OWNERS, **dict.fromkeys(first.written, f.Owner.IMPORT)}
    again = f.plan_photo(
        TAKEOUT, dict(first.fields or {}), _served_after(first, f.Served()), owners
    )
    assert not again.writes
    assert not again.kept
    assert again.fields == first.fields


def test_a_field_the_source_changed_is_written_on_the_next_run() -> None:
    first = f.plan_photo(TAKEOUT, {}, f.Served(), NO_OWNERS)
    served = _served_after(first, f.Served())
    owners = {**NO_OWNERS, **dict.fromkeys(first.written, f.Owner.IMPORT)}
    changed = f.SourceValues(**{**TAKEOUT.__dict__, 'description': 'Pastel de nata, second try'})
    plan = f.plan_photo(changed, dict(first.fields or {}), served, owners)
    assert plan.written == (f.CAPTION,)
    assert plan.caption == 'Pastel de nata, second try'
    assert first.fields is not None
    assert plan.fields is not None
    assert plan.fields[f.CAPTION] != first.fields[f.CAPTION]


def test_with_no_stored_hash_a_source_change_cannot_be_told_from_a_persons_edit() -> None:
    """Why the hashes exist: the same live claim and the same source value, with and without the memory."""
    served = f.Served(caption='the person typed this')
    owners = {**NO_OWNERS, f.CAPTION: f.Owner.OTHER}
    source = f.SourceValues(description='from the source')
    with_memory = f.plan_photo(source, {f.CAPTION: f.value_hash('from the source')}, served, owners)
    assert not with_memory.writes
    assert not with_memory.kept
    changed = f.plan_photo(
        f.SourceValues(description='source, edited'),
        {f.CAPTION: f.value_hash('from the source')},
        served,
        owners,
    )
    assert changed.kept == (f.CAPTION,)
    assert not changed.writes


def test_a_persons_edit_survives_a_rerun_in_which_the_source_also_changed() -> None:
    first = f.plan_photo(TAKEOUT, {}, f.Served(), NO_OWNERS)
    served = f.Served(
        WALL, None, 38.7223, -9.1393, caption='Mine, typed in OpenProcessor', favourite=False
    )
    owners = {
        **NO_OWNERS,
        f.TIME: f.Owner.IMPORT,
        f.PLACE: f.Owner.IMPORT,
        f.CAPTION: f.Owner.OTHER,  # the person's text_set decides the caption
        f.FAVOURITE: f.Owner.OTHER,  # and the person took the heart off
    }
    changed = f.SourceValues(
        **{
            **TAKEOUT.__dict__,
            'description': 'Google changed it',
            'latitude': 41.0,
            'longitude': -8.0,
        }
    )
    plan = f.plan_photo(changed, dict(first.fields or {}), served, owners)
    assert plan.written == (f.PLACE,)
    assert plan.caption is None
    assert plan.kept == (f.CAPTION,)
    assert first.fields is not None
    assert plan.fields is not None
    assert plan.fields[f.CAPTION] == first.fields[f.CAPTION]


def test_an_empty_description_and_an_absent_flag_write_nothing() -> None:
    plan = f.plan_photo(
        f.SourceValues(description='  ', favourite=None), {}, f.Served(caption='keep'), NO_OWNERS
    )
    assert not plan.writes
    assert plan.fields == {}


def test_a_flag_the_source_says_false_is_not_written_when_the_library_already_says_so() -> None:
    plan = f.plan_photo(f.SourceValues(favourite=False), {}, f.Served(favourite=False), NO_OWNERS)
    assert not plan.writes
    assert plan.fields == {f.FAVOURITE: f.value_hash(False)}


def test_the_builders_make_one_capture_claim_for_time_and_place_together() -> None:
    drafts = [
        build.capture(
            1,
            taken_local=WALL,
            offset_minutes=None,
            position=(1.0, 2.0, None),
            actor=ACTOR,
            op_id='op',
        ),
        build.favourite(1, value=True, actor=ACTOR, op_id='op'),
        build.archived(1, value=True, actor=ACTOR, op_id='op'),
    ]
    capture = drafts[0].payload
    assert isinstance(capture, CaptureCorrected)
    assert capture.taken_local == WALL
    assert capture.lat == 1.0
    assert all(d.actor == ACTOR and d.op_id == 'op' for d in drafts)
    # the places a person sets are human claims: they never carry the import actor
    assert place_corrected(1, lat=1.0, lon=2.0, op_id='x').actor != ACTOR
    assert time_corrected(1, taken_local=WALL, offset_minutes=0, op_id='x').actor != ACTOR
    assert archived_set(1, value=True, op_id='x').actor != ACTOR


@pytest.mark.parametrize(('field', 'name'), [('favourite', f.FAVOURITE), ('archived', f.ARCHIVED)])
def test_a_mark_taken_off_at_the_source_is_taken_off_in_the_library(field: str, name: str) -> None:
    def source(value: bool) -> f.SourceValues:
        return (
            f.SourceValues(favourite=value)
            if field == 'favourite'
            else f.SourceValues(archived=value)
        )

    first = f.plan_photo(source(True), {}, f.Served(), NO_OWNERS)
    assert first.written == (name,)
    served = _served_after(first, f.Served())
    owners = {**NO_OWNERS, name: f.Owner.IMPORT}
    again = f.plan_photo(source(False), dict(first.fields or {}), served, owners)
    assert again.written == (name,)
    assert getattr(again, field) is False
    assert (again.fields or {})[name] == f.value_hash(False)


def test_a_mark_a_person_set_stays_when_the_source_says_the_opposite() -> None:
    served = f.Served(favourite=True)
    owners = {**NO_OWNERS, f.FAVOURITE: f.Owner.OTHER}
    plan = f.plan_photo(f.SourceValues(favourite=False), {}, served, owners)
    assert (plan.written, plan.kept) == ((), (f.FAVOURITE,))


@pytest.mark.parametrize(
    'instant',
    [
        dt.datetime(2019, 6, 14, 19, 22, 5, tzinfo=dt.timezone(dt.timedelta(hours=2))),
        dt.datetime(2019, 6, 14, 12, 22, 5, tzinfo=dt.timezone(dt.timedelta(hours=-5))),
        UTC_TIME,
    ],
)
def test_an_instant_with_any_offset_is_the_instant_of_its_utc_form(instant: dt.datetime) -> None:
    served = f.Served(
        wall(2019, 6, 14, 19, 22, 5), wall(2019, 6, 14, 17, 22, 5)
    )  # +120 at 17:22:05Z
    assert f.wanted_time(f.SourceValues(taken_utc=instant), served) is False
    moved = f.Served(wall(2019, 6, 14, 19, 0, 0), wall(2019, 6, 14, 17, 0, 0))
    wish = f.wanted_time(f.SourceValues(taken_utc=instant), moved)
    assert wish == f.TimeWish(wall(2019, 6, 14, 19, 22, 5), 120)


def test_the_same_instant_in_two_offsets_has_one_hash() -> None:
    plus_two = dt.datetime(2019, 6, 14, 19, 22, 5, tzinfo=dt.timezone(dt.timedelta(hours=2)))
    one = f.plan_photo(f.SourceValues(taken_utc=plus_two), {}, f.Served(), NO_OWNERS)
    two = f.plan_photo(f.SourceValues(taken_utc=UTC_TIME), {}, f.Served(), NO_OWNERS)
    assert (one.fields or {})[f.TIME] == (two.fields or {})[f.TIME]
