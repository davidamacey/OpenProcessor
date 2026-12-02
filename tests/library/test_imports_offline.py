"""The parts of a library import that need no database: the location policy, the answer, the served words
and the wire's own checks."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.domain import import_fields as f, import_words as words
from src.schemas.curation.library_tidy import ImportItem
from src.services.library import imports


IMAGE_ID = 'a' * 32


def _item(**kw: object) -> ImportItem:
    return ImportItem(source_ref='Google Photos/x.jpg', image_id=IMAGE_ID, **kw)


def test_a_position_is_stored_as_the_location_policy_allows() -> None:
    values = f.SourceValues(latitude=38.72234, longitude=-9.13931, altitude_m=12.0)
    assert imports._policy_applied(values, 'store') == values
    coarse = imports._policy_applied(values, 'store_coarse')
    assert (coarse.latitude, coarse.longitude, coarse.altitude_m) == (38.72, -9.14, None)
    dropped = imports._policy_applied(values, 'drop')
    assert (dropped.latitude, dropped.longitude, dropped.altitude_m) == (None, None, None)


def test_a_policy_nobody_knows_refuses_a_position_rather_than_storing_it() -> None:
    # fail closed: apply_policy reads the policy name, and an unknown one is not 'store'
    with pytest.raises(ValueError, match='location_policy'):
        imports._policy_applied(f.SourceValues(latitude=1.0, longitude=2.0), 'everything')


def test_the_batch_sentence_names_only_the_counts_that_are_not_zero() -> None:
    assert words.batch_sentence(written=0, unchanged=0, kept=0, refused=0) == 'Nothing to import.'
    assert (
        words.batch_sentence(written=1, unchanged=1, kept=1, refused=0)
        == '1 changed, 1 already up to date, 1 kept your change.'
    )
    said = words.batch_sentence(written=2, unchanged=0, kept=0, refused=1, no_zone=2)
    assert said.startswith('2 changed, 1 not imported.')
    assert '2 photo times came with no time zone' in said


def test_the_result_counts_an_item_once_and_serves_the_refusals() -> None:
    tally = imports._Tally(
        written={('photo', 'a')},
        kept={('photo', 'a'), ('photo', 'b')},
        refusals={('person', 'p'): words.PERSON_REFUSED},
        no_zone=1,
    )
    result = imports._result(4, 4, tally, None)
    assert (result.written, result.kept_person_change, result.refused, result.unchanged) == (
        1,
        2,
        1,
        1,
    )
    assert result.refusals == [f'p: {words.PERSON_REFUSED}']
    assert result.op_id is None
    assert result.no_zone == 1


def test_a_time_is_one_of_a_local_time_or_a_utc_instant() -> None:
    assert _item(taken_utc='2019-06-14T17:22:05Z').taken_utc
    assert _item(taken_local='2019-06-14T18:22:05', offset_minutes=60).offset_minutes == 60
    with pytest.raises(ValidationError):
        _item(taken_utc='2019-06-14T17:22:05Z', taken_local='2019-06-14T18:22:05')
    with pytest.raises(ValidationError):
        _item(taken_utc='2019-06-14T17:22:05')  # an instant names its zone
    with pytest.raises(ValidationError):
        _item(taken_local='2019-06-14T18:22:05Z')  # a wall clock has none
    with pytest.raises(ValidationError):
        _item(offset_minutes=60)  # an offset belongs to a local time
    with pytest.raises(ValidationError):
        _item(taken_utc='yesterday')


def test_the_served_words_cover_every_source_and_subject_of_the_wire() -> None:
    assert set(words.SOURCE_LABELS) == {'takeout', 'immich', 'apple_photos', 'phone'}
    assert set(words.SUBJECT_LABELS) == {'photo', 'album', 'person'}
