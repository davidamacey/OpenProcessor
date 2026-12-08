"""library_eval_encoder_switch: the decisions of the G5 sub-bars, on fake API answers."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.bench import library_eval_encoder_switch as les


def _encoder(
    state: str = 'ready', encoder: str = 'mobileclip', install: str = 'mobileclip'
) -> dict[str, Any]:
    return {
        'encoder': encoder,
        'install_encoder': install,
        'state': state,
        'reason': 'The re-embed with MobileCLIP2-S2 stopped: 1 of 20 photos could not be embedded.',
    }


def _space(target: str, key: str, role: str = 'primary', docs: int | None = 20) -> dict[str, Any]:
    return {
        'target': target,
        'space_key': key,
        'role': role,
        'status': 'ready',
        'docs_with_vector': docs,
    }


SPACES = [_space('frame', 'mc'), _space('item', 'mc'), _space('box', 'mc', docs=5)]
RECORD = {'crop_id': 'c1', 'image_id': 'i1', 'class_name': 'dog', 'class_id': 7}
ROW = {
    'crop_id': 'c1',
    'class_name': 'dog',
    'embedding_states': {'mc': 'embedded', 'pe': 'deferred'},
}


def test_pick_edit_takes_a_row_and_a_class_other_than_its_own() -> None:
    rows = [{'crop_id': 'c1', 'image_id': 'i1', 'class_name': 'cat', 'class_id': 1}]
    classes = [{'class_id': 1, 'class_name': 'cat'}, {'class_id': 7, 'class_name': 'dog'}]
    assert les.pick_edit(rows, classes) == {
        'crop_id': 'c1',
        'image_id': 'i1',
        'class_name': 'dog',
        'class_id': 7,
    }


def test_pick_edit_refuses_when_nothing_can_be_edited() -> None:
    with pytest.raises(les.PreconditionError):
        les.pick_edit([], [{'class_id': 1, 'class_name': 'cat'}])
    with pytest.raises(les.PreconditionError):
        les.pick_edit(
            [{'crop_id': 'c', 'image_id': 'i', 'class_name': 'cat', 'class_id': 1}],
            [{'class_id': 1, 'class_name': 'cat'}],
        )


def test_unreadable_bar_needs_a_failure_of_the_scan() -> None:
    assert (
        les.unreadable_failures({'status': 'completed', 'progress': {'failed': 1, 'unreadable': 0}})
        == []
    )
    assert (
        les.unreadable_failures({'status': 'completed', 'progress': {'failed': 0, 'unreadable': 1}})
        == []
    )
    assert les.unreadable_failures(
        {'status': 'completed', 'progress': {'failed': 0, 'unreadable': 0}}
    )


def test_promoted_passes_when_class_kept_vector_present_and_counts_complete() -> None:
    assert les.promoted_failures(_encoder(), SPACES, 20, RECORD, ROW) == []


def test_promoted_fails_on_each_broken_fact() -> None:
    assert les.promoted_failures(_encoder('failed'), SPACES, 20, RECORD, ROW)
    assert les.promoted_failures(_encoder(encoder='pe'), SPACES, 20, RECORD, ROW)
    assert les.promoted_failures(_encoder(), SPACES, 20, RECORD, {**ROW, 'class_name': 'cat'})
    assert les.promoted_failures(
        _encoder(), SPACES, 20, RECORD, {**ROW, 'embedding_states': {'mc': 'deferred'}}
    )
    assert les.promoted_failures(
        _encoder(), [_space('frame', 'mc', docs=19), *SPACES[1:]], 20, RECORD, ROW
    )
    assert les.promoted_failures(
        _encoder(), [*SPACES[:2], _space('box', 'mc', docs=0)], 20, RECORD, ROW
    )


def test_blocked_passes_only_for_a_failed_state_that_names_the_cause() -> None:
    assert les.blocked_failures(_encoder('failed', encoder='pe')) == []
    assert les.blocked_failures(_encoder('ready'))
    assert les.blocked_failures({**_encoder('failed', encoder='pe'), 'reason': ''})
    assert les.blocked_failures(_encoder('failed', encoder='mobileclip'))


class _FakeApi:
    def __init__(self, active: dict[str, Any] | None) -> None:
        self.active = active
        self.calls: list[tuple[str, Any]] = []

    def get(self, path: str) -> dict[str, Any]:
        if path == '/region_profiles/active':
            return (
                {'source': 'stored', 'active': self.active}
                if self.active
                else {'source': 'default'}
            )
        assert path == '/region_profiles/vehicles'
        return {'revision': 4}

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((path, body))
        return {}


def test_activate_profile_activates_with_the_old_one_as_the_check() -> None:
    api = _FakeApi({'name': 'other', 'revision': 2})
    les.activate_profile(api, 'vehicles')
    assert api.calls == [
        (
            '/region_profiles/vehicles/activate',
            {'revision': 4, 'expected_active': {'name': 'other', 'revision': 2}},
        )
    ]


def test_activate_profile_does_nothing_when_it_is_already_active() -> None:
    api = _FakeApi({'name': 'vehicles', 'revision': 4})
    les.activate_profile(api, 'vehicles')
    assert api.calls == []


def test_prepare_activates_the_profile_before_the_box_edit(tmp_path: Any, monkeypatch: Any) -> None:
    order: list[str] = []
    monkeypatch.setattr(les, 'activate_profile', lambda _a, _n: order.append('activate'))

    def edit(_api: Any) -> dict[str, Any]:
        order.append('edit')
        return RECORD

    monkeypatch.setattr(les, 'prepare_edit', edit)
    monkeypatch.setattr(les, 'scan_folder_source', lambda _a, _n, _f, _t: {'progress': {}})
    monkeypatch.setattr(les, 'unreadable_failures', lambda _r: [])
    les.run_prepare(object(), tmp_path / 's.json', tmp_path, str(tmp_path), 'vehicles')
    assert order == ['activate', 'edit']
