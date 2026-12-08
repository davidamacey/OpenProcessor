"""The ``default`` project record every offline test binds (``tests/conftest.py``).

It lives in its own module so a test or a nested ``conftest.py`` imports it by a unique name
(``from _default_record import DEFAULT_RECORD``): ``from conftest import ...`` resolves to whichever
``conftest`` module pytest loaded first under xdist.
"""

from __future__ import annotations


class _EnvDefaultProjectRecord:
    """The ``default`` project record, with its resources recomputed on
    every access by the same ``resources_for_new`` every project uses --
    so a test that points ``OP_PROJECTS_DATA_ROOT`` / ``OP_STATE_DIR``
    somewhere else sees its own paths, exactly as a freshly bootstrapped ``default`` would."""

    slug = 'default'
    display_name = 'Default'
    description = ''
    status = 'active'
    revision = 1
    created_at = ''
    updated_at = ''
    origin = None
    id = None
    paused_at = None
    paused_by = None
    pre_delete_status = None
    lock_key = None
    storage_prefix = ''
    kind = 'workspace'
    reserved = False

    @property
    def resources(self) -> object:
        from src.config.curation_accessors import base_curation_config
        from src.config.projects import resources_for_new

        return resources_for_new('default', base_curation_config(), lock_key=self.lock_key)


DEFAULT_RECORD = _EnvDefaultProjectRecord()
