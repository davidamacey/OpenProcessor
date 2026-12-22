"""apply_location_policy: the one rule for what a project may keep of a photo's position (CM-4)."""

from __future__ import annotations

import pytest

from src.domain import location_policy as rules
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.location_policy import apply_location_policy


def _meta(lat: float = 47.123456, lon: float = 8.987654) -> CaptureMetadata:
    return CaptureMetadata(
        exif_status='ok',
        taken_local='2024-03-05T14:22:11',
        camera_make='Acme',
        location=CaptureLocation(lat, lon, altitude_m=410.0, accuracy_m=4.0, heading_deg=90.0),
        has_location=True,
    )


def test_store_keeps_the_fix_as_parsed() -> None:
    assert apply_location_policy(_meta(), 'store') == _meta()


def test_store_coarse_rounds_to_a_hundredth_of_a_degree_and_drops_the_detail() -> None:
    out = apply_location_policy(_meta(), 'store_coarse')
    assert out.location == CaptureLocation(47.12, 8.99, precision='coarse')
    assert out.has_location
    assert out.camera_make == 'Acme'


def test_drop_keeps_no_coordinate_but_the_fix_is_still_recorded_as_present() -> None:
    out = apply_location_policy(_meta(), 'drop')
    assert out.location is None
    assert out.has_location
    assert out.taken_local == '2024-03-05T14:22:11'


def test_coarse_rounding_to_zero_zero_is_no_location() -> None:
    assert apply_location_policy(_meta(0.003, 0.004), 'store_coarse').location is None


@pytest.mark.parametrize('policy', ['', 'STORE', 'keep', 'none'])
def test_an_unknown_policy_fails_closed(policy: str) -> None:
    with pytest.raises(ValueError, match='location_policy'):
        apply_location_policy(_meta(), policy)


def test_a_photo_without_a_fix_is_unchanged_by_every_policy() -> None:
    bare = CaptureMetadata(exif_status='absent')
    for policy in ('drop', 'store_coarse', 'store'):
        assert apply_location_policy(bare, policy) == bare


def _v2_meta() -> CaptureMetadata:
    return CaptureMetadata(
        exif_status='ok',
        location=CaptureLocation(
            47.123456, 8.987654, 410.0, 4.0, 90.0, speed_mps=3.5, direction_ref='M', datum='WGS-84'
        ),
        has_location=True,
        camera_serial='SN-0042',
        title='A title',
    )


def test_store_coarse_drops_speed_direction_reference_and_datum_with_the_altitude() -> None:
    out = apply_location_policy(_v2_meta(), 'store_coarse')
    assert out.location == CaptureLocation(47.12, 8.99, precision='coarse')
    assert (out.camera_serial, out.title) == ('SN-0042', 'A title')


def test_drop_removes_the_whole_fix_and_keeps_the_text_fields() -> None:
    out = apply_location_policy(_v2_meta(), 'drop')
    assert out.location is None
    assert (out.camera_serial, out.title) == ('SN-0042', 'A title')


@pytest.mark.parametrize(
    ('policy', 'places', 'towns'),
    [('store', True, True), ('store_coarse', True, False), ('drop', False, False),
     (None, False, False), ('everything', False, False)],
)  # fmt: skip
def test_what_a_policy_names_fails_closed(policy: str | None, places: bool, towns: bool) -> None:
    assert (rules.serves_places(policy), rules.serves_towns(policy)) == (places, towns)


@pytest.mark.parametrize(
    ('policy', 'expected'),
    [('store', (47.123456, 8.987654)), ('store_coarse', (47.12, 8.99)), ('drop', None),
     (None, None)],
)  # fmt: skip
def test_a_position_is_kept_only_as_the_policy_allows(
    policy: str | None, expected: tuple[float, float] | None
) -> None:
    assert rules.position_within(47.123456, 8.987654, policy) == expected


def test_a_position_with_a_missing_half_or_rounding_to_null_island_is_none() -> None:
    assert rules.position_within(None, 8.0, 'store') is None
    assert rules.position_within(47.0, None, 'store') is None
    assert rules.position_within(0.001, 0.002, 'store_coarse') is None


@pytest.mark.parametrize(
    ('policy', 'purged', 'due'),
    [('drop', None, True), ('drop', 'store_coarse', True), ('drop', 'drop', False),
     ('store_coarse', None, True), ('store_coarse', 'store_coarse', False), ('store', None, False)],
)  # fmt: skip
def test_a_purge_is_due_while_the_record_differs_from_a_tightened_policy(
    policy: str, purged: str | None, due: bool
) -> None:
    assert rules.purge_due(policy, purged) is due
