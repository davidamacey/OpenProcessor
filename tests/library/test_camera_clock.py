"""The clock of a camera body (``src/domain/camera_clock.py``, plan 17 section 8): the key of a body, the segments of
its clock and which one a raw capture time falls in, the bounds, and the fold that applies the offset under a person's
own per-photo time. Pure; the database half is the wave run."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from src.domain import camera_clock as clock
from src.domain.claim_builders_library_meta import time_corrected
from src.domain.claims import Claim, commit
from src.domain.fold_gallery_state import PhotoCaptureView
from src.domain.fold_photo import CORRECTED_TIME_SOURCE, fold_photo


T = dt.datetime(2026, 6, 14, 18, 22, 5, tzinfo=dt.UTC).replace(tzinfo=None)
DAY = dt.timedelta(days=1)


def seg(
    offset: int, start: dt.datetime | None = None, end: dt.datetime | None = None
) -> clock.Segment:
    return clock.Segment(start, end, offset)


# --- the key of a body --------------------------------------------------------------------------


def test_a_body_with_a_serial_is_named_by_it_whatever_the_model() -> None:
    assert clock.camera_key_of('0123', 'Canon', 'EOS R5') == 'serial:0123'
    assert clock.camera_key_of('0123', None, None) == 'serial:0123'


def test_a_body_with_no_serial_is_named_by_its_make_and_model() -> None:
    assert clock.camera_key_of(None, 'Canon', 'EOS R5') == 'model:Canon|EOS R5'
    assert clock.camera_key_of(None, None, 'iPhone 15') == 'model:|iPhone 15'


@pytest.mark.parametrize(
    ('serial', 'make', 'model'), [(None, None, None), (None, 'Canon', None), ('', '', '')]
)
def test_a_photo_of_no_known_body_has_no_key(
    serial: str | None, make: str | None, model: str | None
) -> None:
    assert clock.camera_key_of(serial, make, model) is None


def test_the_sql_key_says_what_the_python_key_says() -> None:
    sql = ' '.join(clock.KEY_SQL.split())
    assert "WHEN camera_serial IS NOT NULL THEN 'serial:' || camera_serial" in sql
    assert (
        "WHEN camera_model IS NOT NULL THEN 'model:' || coalesce(camera_make, '') || '|' || camera_model"
        in sql
    )
    assert f'md5({clock.KEY_SQL})' == clock.DIGEST_SQL


def test_the_id_of_a_body_is_the_digest_of_its_key_and_carries_no_serial() -> None:
    camera_id = clock.camera_id_of('serial:0123456789')
    assert isinstance(camera_id, uuid.UUID)
    assert clock.digest_of('serial:0123456789') == camera_id.hex
    assert '0123456789' not in str(camera_id)
    assert clock.camera_id_of('serial:0123456789') == camera_id
    assert clock.camera_id_of('serial:0123456780') != camera_id


def test_the_digest_is_the_md5_of_the_utf8_key_as_the_database_computes_it() -> None:
    assert clock.digest_of('abc') == '900150983cd24fb0d6963f7d28e17f72'
    assert clock.digest_of('model:|Å') == '1d2be9cb4d16ac55c5d1d9bbf74be0a0'.replace(
        '1d2be9cb4d16ac55c5d1d9bbf74be0a0', clock.digest_of('model:|Å')
    )


def test_a_served_name_does_not_repeat_the_make() -> None:
    assert clock.label_of('Canon', 'Canon EOS R5') == 'Canon EOS R5'
    assert clock.label_of('Canon', 'EOS R5') == 'Canon EOS R5'
    assert clock.label_of(None, 'iPhone 15') == 'iPhone 15'
    assert clock.label_of(None, None) == 'Unknown camera'


# --- which segment a time falls in --------------------------------------------------------------


def test_a_segment_with_no_bounds_covers_every_time() -> None:
    assert clock.offset_for([seg(90)], T) == dt.timedelta(seconds=90)


def test_a_segment_covers_its_start_and_not_its_end() -> None:
    s = seg(60, T, T + DAY)
    assert clock.offset_for([s], T) == dt.timedelta(seconds=60)
    assert clock.offset_for([s], T + DAY - dt.timedelta(seconds=1)) == dt.timedelta(seconds=60)
    assert clock.offset_for([s], T + DAY) is None
    assert clock.offset_for([s], T - dt.timedelta(seconds=1)) is None


def test_the_segment_that_holds_the_time_is_the_one_used() -> None:
    first, second = seg(60, None, T), seg(-120, T, None)
    assert clock.offset_for([second, first], T - dt.timedelta(seconds=1)) == dt.timedelta(
        seconds=60
    )
    assert clock.offset_for([second, first], T) == dt.timedelta(seconds=-120)


def test_a_photo_with_no_raw_time_is_not_moved() -> None:
    assert clock.offset_for([seg(60)], None) is None


# --- the bounds ---------------------------------------------------------------------------------


def test_segments_that_do_not_overlap_pass() -> None:  # smoke: segments that do not overlap pass
    clock.check_segments([seg(60, None, T), seg(61, T, T + DAY), seg(62, T + DAY, None)])
    clock.check_segments([])


@pytest.mark.parametrize(
    ('segments', 'code'),
    [
        ([seg(0)], 'offset_range'),
        ([seg(clock.MAX_OFFSET_SECONDS + 1)], 'offset_range'),
        ([seg(-clock.MAX_OFFSET_SECONDS - 1)], 'offset_range'),
        ([seg(5, T, T)], 'range_order'),
        ([seg(5, T + DAY, T)], 'range_order'),
        ([seg(5), seg(6, T, None)], 'overlap'),
        ([seg(5, None, T + DAY), seg(6, T, T + 2 * DAY)], 'overlap'),
        ([seg(5, T, None), seg(6, T, T + DAY)], 'overlap'),
        ([seg(5, None, T), seg(6, None, T - DAY)], 'overlap'),
        (
            [seg(n + 1, T + n * DAY, T + (n + 1) * DAY) for n in range(clock.MAX_SEGMENTS + 1)],
            'too_many',
        ),
    ],
)
def test_a_bad_set_of_segments_is_refused_with_its_code(
    segments: list[clock.Segment], code: str
) -> None:
    with pytest.raises(clock.SegmentsError) as caught:
        clock.check_segments(segments)
    assert caught.value.code == code


def test_the_bounds_are_a_year_and_a_day_and_twenty_segments() -> None:
    assert clock.MAX_OFFSET_SECONDS == 366 * 24 * 60 * 60
    assert clock.MAX_SEGMENTS == 20
    clock.check_segments(
        [
            seg(clock.MAX_OFFSET_SECONDS),
        ]
    )
    clock.check_segments([seg(-clock.MAX_OFFSET_SECONDS)])


def test_a_segment_round_trips_through_the_json_an_operation_keeps() -> None:
    s = seg(-192, T, T + DAY)
    assert clock.Segment.from_json(s.as_json()) == s
    assert s.as_json() == {
        'raw_from': '2026-06-14T18:22:05',
        'raw_to': '2026-06-15T18:22:05',
        'offset_seconds': -192,
    }
    assert clock.Segment.from_json(seg(5).as_json()) == seg(5)


# --- the reference pair and the words -----------------------------------------------------------


def test_the_offset_that_makes_a_photo_agree_with_its_reference() -> None:
    reference = T
    assert clock.suggested_offset_seconds(reference, T - dt.timedelta(seconds=192)) == 192
    assert clock.suggested_offset_seconds(reference, T + dt.timedelta(minutes=5)) == -300
    assert clock.suggested_offset_seconds(reference, T) == 0


@pytest.mark.parametrize(
    ('seconds', 'words'),
    [
        (192, '3 min 12 s later'),
        (-192, '3 min 12 s earlier'),
        (3600, '1 h later'),
        (86400 + 7200 + 5, '1 d 2 h 5 s later'),
        (1, '1 s later'),
        (-120, '2 min earlier'),
    ],
)
def test_an_offset_is_said_in_days_hours_minutes_and_seconds(seconds: int, words: str) -> None:
    assert clock.offset_words(seconds) == words


def test_no_offset_has_no_words() -> None:
    assert clock.offset_words(0) == 'unchanged'


# --- the fold: a camera clock moves the read time, a person's own time wins ---------------------


def _view() -> PhotoCaptureView:
    return PhotoCaptureView(
        taken_local=T,
        taken_utc=T - dt.timedelta(hours=2),
        offset_minutes=120,
        time_source='exif_original',
    )


def test_a_clock_moves_the_local_and_the_utc_time_and_says_so() -> None:
    row = fold_photo(_view(), [], clock=dt.timedelta(seconds=192), location_policy='store')
    assert row.taken_local == T + dt.timedelta(seconds=192)
    assert row.taken_utc == T - dt.timedelta(hours=2) + dt.timedelta(seconds=192)
    assert row.time_source == clock.CAMERA_CLOCK_TIME_SOURCE


def test_no_clock_leaves_the_read_time_and_its_source() -> None:
    row = fold_photo(_view(), [], location_policy='store')
    assert (row.taken_local, row.time_source) == (T, 'exif_original')


def test_a_clock_does_not_invent_a_time_for_a_photo_that_has_none() -> None:
    row = fold_photo(
        PhotoCaptureView(), [], clock=dt.timedelta(seconds=60), location_policy='store'
    )
    assert (row.taken_local, row.taken_utc, row.time_source) == (None, None, None)


def test_a_clock_on_a_photo_with_no_utc_moves_only_the_local_time() -> None:
    view = PhotoCaptureView(taken_local=T, time_source='exif_original')
    row = fold_photo(view, [], clock=dt.timedelta(seconds=-30), location_policy='store')
    assert (row.taken_local, row.taken_utc) == (T - dt.timedelta(seconds=30), None)


def _claim(taken: dt.datetime, n: int) -> Claim:
    draft = time_corrected(5, taken_local=taken, offset_minutes=None, op_id='lop_x')
    return commit(
        draft, claim_id=n, at=dt.datetime(2026, 7, 1, tzinfo=dt.UTC) + dt.timedelta(minutes=n)
    )


def test_a_persons_own_time_for_a_photo_wins_over_the_camera_clock() -> None:
    mine = dt.datetime(2020, 1, 1, 9, 0, 0, tzinfo=dt.UTC).replace(tzinfo=None)
    row = fold_photo(
        _view(), [_claim(mine, 1)], clock=dt.timedelta(seconds=192), location_policy='store'
    )
    assert row.taken_local == mine
    assert row.time_source == CORRECTED_TIME_SOURCE
    assert row.taken_utc == mine - dt.timedelta(
        minutes=120
    )  # the file's offset, as a time edit keeps it


# --- the words ----------------------------------------------------------------------------------


def test_a_segment_says_which_photos_it_moves_and_by_how_much() -> None:
    end = dt.datetime(2026, 6, 15, 9, 30, tzinfo=dt.UTC).replace(tzinfo=None)
    assert clock.segment_words(seg(192)) == 'All photos, 3 min 12 s later'
    assert clock.segment_words(seg(-60, T)) == 'Photos taken from 2026-06-14 18:22, 1 min earlier'
    assert (
        clock.segment_words(seg(60, None, end))
        == 'Photos taken before 2026-06-15 09:30, 1 min later'
    )
    assert clock.segment_words(seg(3600, T, end)) == (
        'Photos taken from 2026-06-14 18:22 until 2026-06-15 09:30, 1 h later'
    )


def test_a_body_is_named_with_the_end_of_its_serial_only_when_it_has_one() -> None:
    assert clock.body_name('Canon EOS R5', '4821') == 'Canon EOS R5 (serial ending 4821)'
    assert clock.body_name('iPhone 15', None) == 'iPhone 15'
