"""A workspace is refused with one sentence when the install lacks the project tiers.

No database: the refusal is raised before the first read or write of a create.
"""

from __future__ import annotations

import asyncio

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.projects import lifecycle


LIBRARY_ONLY = 'core,cropwright,render'
WIDE = 'core,curation,vlm,trainer,cropwright,render'


def _validate(slug: str = 'cars', kind: str = 'workspace') -> None:
    asyncio.run(lifecycle.validate_create(slug=slug, kind=kind))


def test_a_workspace_is_refused_with_the_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TIERS', LIBRARY_ONLY)
    with pytest.raises(RequestRejectedError) as raised:
        _validate()
    assert raised.value.status_code == 409
    detail = raised.value.detail
    assert detail['error'] == 'project_tiers_off'
    for word in ('curation', 'vlm', 'trainer'):
        assert word in detail['message']
    assert '--tiers core,curation,vlm,trainer,cropwright,render' in detail['message']


def test_a_library_is_never_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: a library is never refused
    monkeypatch.setenv('OP_TIERS', LIBRARY_ONLY)
    _validate(kind='library')


def test_an_unmanaged_install_refuses_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: an unmanaged install refuses nothing
    monkeypatch.delenv('OP_TIERS', raising=False)
    _validate()


def test_the_wide_install_refuses_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # smoke: the wide install refuses nothing
    monkeypatch.setenv('OP_TIERS', WIDE)
    _validate()


def test_the_other_creators_reach_the_same_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The send route's `new` target and a combine claim a workspace through `claim_project`."""
    monkeypatch.setenv('OP_TIERS', LIBRARY_ONLY)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(lifecycle.claim_project(slug='cars', display_name='Cars'))
    assert raised.value.detail['error'] == 'project_tiers_off'


def test_the_slug_check_comes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TIERS', LIBRARY_ONLY)
    with pytest.raises(RequestRejectedError) as raised:
        _validate(slug='Not A Slug')
    assert raised.value.status_code == 422
    assert raised.value.detail['error'] == 'slug_invalid'


def test_the_sentence_adds_only_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TIERS', 'core,vlm,cropwright')
    with pytest.raises(RequestRejectedError) as raised:
        _validate()
    message = raised.value.detail['message']
    assert '--tiers core,curation,vlm,trainer,cropwright.' in message
