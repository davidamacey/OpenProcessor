"""``installed_models``: a model counts as installed only when the repository holds weights for it.

The engine's repository index lists a directory that has a ``config.pbtxt`` and nothing else (a model
whose weights were never installed, such as the plate detector of an install that supplied none) with no
version, state ``UNAVAILABLE`` and the reason ``unloaded``, the same words it uses for a model it unloaded
on purpose. Only the version tells them apart.
"""

from __future__ import annotations

from src.services.models.model_readiness import installed_models


def _entry(name: str, version: str, state: str, reason: str = '') -> dict[str, str]:
    return {'name': name, 'version': version, 'state': state, 'reason': reason}


def test_a_config_only_model_is_not_installed() -> None:
    index = [_entry('identity_text_detector', '', 'UNAVAILABLE', 'unloaded')]
    assert installed_models(index) == frozenset()


def test_a_model_with_a_version_that_is_unloaded_is_installed() -> None:
    index = [_entry('identity_text_detector', '1', 'UNAVAILABLE', 'unloaded')]
    assert installed_models(index) == {'identity_text_detector'}


def test_a_ready_model_is_installed_and_the_others_are_judged_one_by_one() -> None:
    index = [
        _entry('pe_image_encoder', '1', 'READY'),
        _entry('identity_text_detector', '', 'UNAVAILABLE', 'unloaded'),
        _entry('broken', '1', 'UNAVAILABLE', 'load failed: bad tensor'),
    ]
    assert installed_models(index) == {'pe_image_encoder'}
