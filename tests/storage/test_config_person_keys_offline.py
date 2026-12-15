"""Revision 0066: the config tables keep the person as a key, and the models say the same."""

from __future__ import annotations

import importlib

import _unused_schema_plan as unused  # tests/db is put on the path by tests/conftest.py

from src.db.migrations.schema_0036.seams import UPDATED_BY_SQL
from src.db.models.config import (
    ConfigActivation,
    ConfigActivationEvent,
    ConfigRevision,
    ProjectSettings,
)


MODULE = 'src.db.migrations.versions.0066_config_person_keys'


def test_the_revision_chains_after_the_near_folds_probe() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0066_config_person_keys'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0065_near_folds_key_probe'


def test_every_migrated_column_is_a_model_column_with_the_database_default() -> None:
    module = importlib.import_module(MODULE)
    models = {
        'config_revisions': ConfigRevision,
        'config_activations': ConfigActivation,
        'config_activation_events': ConfigActivationEvent,
        'project_settings': ProjectSettings,
    }
    assert {t for t, _ in module.COLUMNS} == set(models)
    for table, column in module.COLUMNS:
        if column in unused.DROPPED_COLUMNS_0099.get(table, ()):
            assert column not in models[table].__table__.c, 'revision 0099 drops it'
            continue
        mapped = models[table].__table__.c[column]
        assert mapped.nullable
        assert 'op_scope_user()' in str(mapped.server_default.arg)
        assert {fk.target_fullname for fk in mapped.foreign_keys} == {'users.user_key'}


def test_the_stamping_trigger_is_the_one_of_revision_0036() -> None:
    module = importlib.import_module(MODULE)
    assert 'NEW.updated_by_user_key := op_scope_user();' in UPDATED_BY_SQL
    assert module.STAMPED == 'project_settings'
