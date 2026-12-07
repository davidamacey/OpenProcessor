"""Who a config write names: a plain label beside the person's key; the key resolves to the public id on the
wire, and a person nobody can name shows the label."""

from __future__ import annotations

import datetime as dt
import uuid
from unittest.mock import patch

from src.db.repos.config_base import DEFAULT_ACTOR, ConfigDoc, actor_label
from src.db.session import Actor
from src.services.config_store import authors
from src.services.config_store.documents import stored_from_doc
from src.services.config_store.kind_records import KindRecord, stored_record


def test_a_named_actor_is_stored_as_given() -> None:
    assert actor_label('upgrade') == 'upgrade'


def test_no_name_stores_the_bound_person_else_system_in_the_write_itself() -> None:
    with patch('src.db.repos.config_base.current_actor', return_value=Actor('user', 7)):
        assert actor_label() == 'user'
    with patch('src.db.repos.config_base.current_actor', return_value=Actor('system', None, 'x')):
        assert actor_label() == DEFAULT_ACTOR
    with patch('src.db.repos.config_base.current_actor', return_value=None):
        assert actor_label() == DEFAULT_ACTOR


def _doc(label: str, key: int | None) -> ConfigDoc:
    now = dt.datetime.now(dt.UTC)
    return ConfigDoc(
        uuid.uuid4(),
        None,
        'prompt_pack',
        'p',
        2,
        {},
        '',
        now,
        now,
        label,
        key,
        None,
        None,
        2,
        None,
    )


def test_the_person_reaches_the_stored_config_and_every_record_built_from_it() -> None:
    person = str(uuid.uuid4())
    stored = stored_from_doc(_doc('user', 7), {7: person})
    assert stored.updated_by == person
    record = stored_record(
        KindRecord,
        etag_prefix='region_profile',
        stored=stored,
        name='p',
        active_ref=(None, None),
        read_only=False,
    )
    assert record.updated_by == person


def test_a_person_nobody_can_name_and_a_system_write_show_the_label() -> None:
    assert stored_from_doc(_doc('user', 7), {}).updated_by == 'user'
    assert stored_from_doc(_doc('system', None), {7: 'x'}).updated_by == 'system'
    assert authors.author('system', None, {}) == 'system'
