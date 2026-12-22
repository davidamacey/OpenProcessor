"""The nine library settings chapter 9 adds: their defaults and what each refuses (offline)."""

from __future__ import annotations

import uuid

import pytest

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_create import LibrarySettings, LibrarySettingsPatch
from src.services.library import settings
from src.services.system_capabilities import PlateTextStatus
from tests._fake_args import fake_session
from tests._server_settings_fake import serve_models_off


def _patch(**fields: object) -> LibrarySettingsPatch:
    return LibrarySettingsPatch.model_validate({'expected_revision': 0, **fields})


def test_a_library_with_no_stored_keys_reads_the_chapter_9_defaults() -> None:
    values = settings.values_of({})
    assert values.faces_enabled is True
    assert values.quarantine is False
    assert values.quarantine_days == 30
    assert values.face_regions_import is False
    assert values.face_regions_export is False
    assert values.storage_tree is False
    assert values.storage_tree_template == '{yyyy}/{yyyy}-{MM}-{dd}/{filename}'
    assert values.health_check_minutes == 60
    assert values.health_check_share == 0.05


def test_the_defaults_are_the_ones_the_served_wire_model_carries() -> None:
    values = settings.values_of({})
    for key in (
        'faces_enabled', 'quarantine', 'quarantine_days', 'face_regions_import',
        'face_regions_export', 'storage_tree', 'storage_tree_template',
        'health_check_minutes', 'health_check_share',
    ):  # fmt: skip
        assert LibrarySettings.model_fields[key].default == getattr(values, key), key


def test_a_stored_key_overrides_its_default() -> None:
    values = settings.values_of(
        {'quarantine_days': 90, 'storage_tree_template': '{yyyy}/{filename}'}
    )
    assert values.quarantine_days == 90
    assert values.storage_tree_template == '{yyyy}/{filename}'


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('quarantine_days', 1), ('quarantine_days', 365),
        ('health_check_minutes', 5), ('health_check_minutes', 600),
        ('health_check_share', 0.001), ('health_check_share', 1),
        ('storage_tree_template', '{yyyy}/{MM}/{dd}/{camera}/{album}/{filename}'),
        ('storage_tree_template', 'photos/{filename}'),
    ],
)  # fmt: skip
def test_a_value_inside_its_bounds_is_stored(key: str, value: object) -> None:
    assert settings.patched({}, _patch(**{key: value}))[key] == value


@pytest.mark.parametrize(
    ('key', 'value'),
    [('quarantine_days', 366), ('health_check_minutes', 601), ('health_check_minutes', 4)],
)
def test_a_value_outside_its_bounds_is_refused_422(key: str, value: object) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(**{key: value}))
    assert raised.value.status_code == 422
    assert raised.value.detail['error'] == 'invalid_request'
    assert key in raised.value.detail['message']


def test_a_share_below_one_in_a_thousand_is_refused() -> None:
    # the wire model alone allows any share above zero; the setting's own floor is 0.001
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(health_check_share=0.0005))
    assert raised.value.status_code == 422


@pytest.mark.parametrize(
    'template',
    [
        '../{filename}',
        '{yyyy}/../{filename}',
        '/srv/photos/{filename}',
        '\\share\\{filename}',
        '{year}/{filename}',
        '{yyyy}/{FILENAME}',
        '{yyyy/{filename}',
        'plain}/{filename}',
    ],
)
def test_a_tree_layout_outside_the_closed_tokens_or_leaving_the_tree_is_refused(
    template: str,
) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(storage_tree_template=template))
    assert raised.value.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(('deployment', 'served'), [('true', True), ('false', False)])
async def test_the_settings_serve_whether_the_deployment_has_faces_on(
    monkeypatch: pytest.MonkeyPatch, deployment: str, served: bool
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', deployment)

    async def no_home(*_a: object) -> None:
        return None

    async def served_reading(*_a: object) -> dict[str, object]:
        return {
            'plate_text_mode': 'raw',
            'plate_text_available': True,
            'plate_text_unavailable_reason': None,
            'plate_text_reader': 'pair',
        }

    monkeypatch.setattr(settings, 'home_inferred', no_home)
    monkeypatch.setattr(settings, '_plate_reading', served_reading)
    serve_models_off(monkeypatch)
    wire = await settings._wire(
        fake_session(),
        uuid.uuid4(),
        settings.values_of({'faces_enabled': True}),
        plates=PlateTextStatus(True, None, 'ok', 'pair'),
    )
    assert wire.faces_available is served
    assert wire.faces_enabled is True  # the library's own switch is a separate fact


def test_the_deployment_flag_is_read_only() -> None:
    assert 'faces_available' in LibrarySettings.model_fields
    assert 'faces_available' not in LibrarySettingsPatch.model_fields


def test_the_tree_cannot_be_turned_on_for_a_bucket_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, 'store_is_bucket', lambda: True)
    with pytest.raises(RequestRejectedError) as raised:
        settings.patched({}, _patch(storage_tree=True))
    assert raised.value.status_code == 409
    assert 'bucket' in str(raised.value)
    assert settings.patched({}, _patch(storage_tree=False))['storage_tree'] is False


def test_the_tree_can_be_turned_on_for_a_folder_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, 'store_is_bucket', lambda: False)
    assert settings.patched({}, _patch(storage_tree=True))['storage_tree'] is True
