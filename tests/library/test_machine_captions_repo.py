"""The machine-caption repository and the word-search document (plan 23 card F18a), without a database: the statements
the code sends, and that the search document reads a caption only while the library's switch is on."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from sqlalchemy.dialects import postgresql

from src.db.repos import photo_machine_captions as captions, search_copy
from src.db.repos.photo_machine_captions import MachineCaption
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=7)


class _Recorder:
    """A session that keeps every statement it is asked to run and answers nothing."""

    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, statement: Any, *_args: object, **_kw: object) -> Any:
        self.statements.append(statement)
        return type('Result', (), {'rowcount': 1})()


def _sql(statement: Any) -> str:
    return ' '.join(str(statement.compile(dialect=postgresql.dialect())).split())


def test_the_search_document_reads_the_caption_of_the_photo_under_the_switch() -> None:
    sql = ' '.join(str(search_copy._REFRESH).split())
    assert 'FROM photo_machine_captions mcap' in sql
    assert 'mcap.project_id = p.project_id AND mcap.photo_key = p.photo_key' in sql
    assert "st.library ->> 'machine_captions' = 'false'" in sql
    assert 'bx.body, mc.body)' in sql


def test_the_switch_is_read_from_the_project_settings_of_the_photos_project() -> None:
    sql = ' '.join(str(search_copy._REFRESH).split())
    assert 'FROM project_settings st WHERE st.project_id = p.project_id' in sql


def test_the_page_of_photos_to_caption_skips_hidden_locked_trashed_and_captioned() -> None:
    sql = ' '.join(str(captions.UNCAPTIONED_PAGE).split())
    assert "p.media_kind = 'photo'" in sql
    assert "p.source_state = 'present'" in sql
    assert 'NOT s.hidden AND NOT s.locked AND s.trashed_at IS NULL' in sql
    assert 'NOT EXISTS (SELECT 1 FROM photo_machine_captions c' in sql
    assert 'p.photo_key > :after' in sql
    assert 'ORDER BY p.photo_key LIMIT :limit' in sql
    assert 'OFFSET' not in sql


def test_a_batch_of_captions_is_one_statement_that_keeps_the_time_of_an_unchanged_text() -> None:
    recorder = _Recorder()
    asyncio.run(
        captions.upsert_captions(
            fake_session(recorder),
            PROJECT,
            [MachineCaption(1, 'a dog', 'model-a'), MachineCaption(2, 'a boat', 'model-a')],
        )
    )
    assert len(recorder.statements) == 1
    sql = _sql(recorder.statements[0])
    assert 'INSERT INTO photo_machine_captions' in sql
    assert 'ON CONFLICT (project_id, photo_key) DO UPDATE' in sql
    assert (
        '(photo_machine_captions.text, photo_machine_captions.model_label) IS DISTINCT FROM' in sql
    )


def test_no_caption_is_no_statement() -> None:
    recorder = _Recorder()
    asyncio.run(captions.upsert_captions(fake_session(recorder), PROJECT, []))
    assert recorder.statements == []


def test_a_rebuild_before_the_captions_table_exists_leaves_the_caption_out() -> None:
    sql = search_copy.rebuild_documents_sql('x', captions=False)
    assert 'photo_machine_captions' not in sql
    assert 'mc.body' not in sql
    assert 'bx.body))' in sql
    assert 'photo_machine_captions' in search_copy.rebuild_documents_sql('x')


def test_revision_0086_rebuilds_documents_without_the_captions_table() -> None:
    """Revision 0086 runs before ``0102_photo_machine_captions``: its rebuild may not name a table that is not there."""
    import importlib
    import io

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        importlib.import_module('src.db.migrations.versions.0086_copy_text_searchable').upgrade()
    sql = buffer.getvalue()
    assert 'INSERT INTO photo_search' in sql
    assert 'photo_machine_captions' not in sql


def test_the_check_before_a_write_is_the_pages_own_conditions_over_the_given_keys() -> None:
    sql = ' '.join(str(captions.ELIGIBLE_NOW).split())
    assert 'NOT s.hidden AND NOT s.locked AND s.trashed_at IS NULL' in sql
    assert 'NOT EXISTS (SELECT 1 FROM photo_machine_captions c' in sql
    assert 'p.photo_key = ANY(:keys)' in sql
    assert asyncio.run(captions.still_eligible(fake_session(_Recorder()), PROJECT, [])) == []
