"""Every service that can build a project record gets the scratch folder setting.

With a bucket store (``OP_STORAGE_URL=s3://...``) ``record_from_row`` -> ``resources_from_stored`` ->
``_export_root`` asks ``scratch_root()`` for the folder where an export is built, and ``scratch_root``
raises when ``OP_STORAGE_SCRATCH_ROOT`` is unset. ``db-migrate`` builds the ``default`` project's
record (``bootstrap_default_project``) and reads ``OP_STORAGE_URL`` from ``.env`` like the workers, so
it needs the setting too, or a ``--storage local-s3`` install stops at the first one-shot.

Parsed YAML only; no container runs. Docs: ``environment`` and ``env_file`` of a service
https://docs.docker.com/reference/compose-file/services/#environment (``environment`` wins over
``env_file``; an ``.env`` value reaches a service only through ``env_file`` or ``environment``).
"""

from __future__ import annotations

from typing import Any

from compose._helpers import _services
from compose.test_store_volume import env


SCRATCH = 'OP_STORAGE_SCRATCH_ROOT'
STORE_URL = 'OP_STORAGE_URL'
API_IMAGES = ('OP_API_IMAGE', 'OP_MEDIA_IMAGE', 'OP_EVALUATOR_IMAGE', 'OP_TRAINER_IMAGE')
# The application image, the store URL arrives from ``.env`` (env_file), and no code path of the
# service builds a project record or touches the store: they only publish tasks or serve Celery's UI.
NO_STORE_USE = {
    'jobs-beat': 'celery beat only enqueues tasks',
    'flower': "Celery's monitoring UI",
}


def _runs_the_application_image(service: dict[str, Any]) -> bool:
    return any(name in str(service.get('image', '')) for name in API_IMAGES)


def _sees_the_store_url(service: dict[str, Any]) -> bool:
    return STORE_URL in env(service) or bool(service.get('env_file'))


def test_every_store_reader_has_the_scratch_root() -> None:
    missing = [
        name
        for name, service in _services().items()
        if _runs_the_application_image(service)
        and _sees_the_store_url(service)
        and name not in NO_STORE_USE
        and SCRATCH not in env(service)
    ]
    assert not missing, f'{SCRATCH} is missing for: {missing}'


def test_the_exemptions_are_real_services_that_lack_it() -> None:
    services = _services()
    for name in NO_STORE_USE:
        assert name in services, f'{name} is not a service any more: drop it from NO_STORE_USE'
        assert SCRATCH not in env(services[name]), (
            f'{name} has the setting: drop it from NO_STORE_USE'
        )
