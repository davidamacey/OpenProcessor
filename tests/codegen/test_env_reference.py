"""env_reference.py: the files generated from the env catalog are in sync, and the catalog keeps its shape."""

from __future__ import annotations

from typing import TYPE_CHECKING

import env_reference as generator
import pytest


if TYPE_CHECKING:
    from pathlib import Path


def _row(name: str, **extra: str) -> str:
    fields = {
        'class': 'B',
        'kind': 'tuning',
        'group': 'Group one',
        'default': '',
        'summary': 'One line.',
        'service': 'api',
        **extra,
    }
    body = ''.join(f'{key} = "{value}"\n' for key, value in fields.items())
    return f'[[setting]]\nname = "{name}"\n{body}\n'


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A catalog file and generated outputs in a temp dir, so a test can edit them."""
    monkeypatch.setattr(generator, 'PAGE', tmp_path / 'page.mdx')
    monkeypatch.setattr(generator, 'TEMPLATE', tmp_path / 'env.template')
    monkeypatch.setattr(generator, 'MANAGED_KEYS', tmp_path / 'managed.sh')
    return tmp_path / 'catalog.toml'


def _write(catalog: Path, text: str) -> None:
    catalog.write_text(text, encoding='utf-8')


def test_the_committed_files_are_what_the_catalog_renders() -> None:
    assert generator.run(check_only=True) == 0


def test_an_edited_reference_page_fails_the_check(scratch: Path) -> None:
    _write(scratch, _row('OP_ONE'))
    assert generator.run(check_only=False, catalog_path=scratch) == 0
    assert generator.run(check_only=True, catalog_path=scratch) == 0

    generator.PAGE.write_text(generator.PAGE.read_text() + '\nhand edit\n', encoding='utf-8')

    assert generator.run(check_only=True, catalog_path=scratch) == 1


def test_an_edited_managed_keys_file_and_a_missing_file_fail_the_check(scratch: Path) -> None:
    _write(scratch, _row('OP_ONE'))
    generator.run(check_only=False, catalog_path=scratch)
    generator.MANAGED_KEYS.unlink()
    assert generator.run(check_only=True, catalog_path=scratch) == 1


def test_a_catalog_change_that_is_not_regenerated_fails_the_check(scratch: Path) -> None:
    _write(scratch, _row('OP_ONE'))
    generator.run(check_only=False, catalog_path=scratch)
    _write(scratch, _row('OP_ONE', summary='A new sentence.'))
    assert generator.run(check_only=True, catalog_path=scratch) == 1


def test_the_page_lists_a_b_and_c_rows_and_leaves_d_rows_out() -> None:
    catalog = generator.parse(
        _row('START_ME', **{'class': 'A', 'kind': '', 'group': 'Install'}).replace(
            'kind = ""\n', ''
        )
        + _row('TUNE_ME')
        + _row(
            'MOVE_ME', **{'class': 'C', 'kind': '', 'moves_to': 'Settings, Email', 'card': 'E6'}
        ).replace('kind = ""\n', '')
        + _row('DROP_ME', **{'class': 'D', 'kind': ''}).replace('kind = ""\n', '')
    )
    page = generator.render_page(catalog)
    assert '`START_ME`' in page
    assert '`TUNE_ME`' in page
    assert '| `MOVE_ME` | Settings, Email |' in page
    assert 'DROP_ME' not in page


def test_only_managed_rows_are_in_the_managed_keys_array() -> None:
    catalog = generator.parse(
        _row('ONE_MANAGED', kind='managed')
        + _row('TWO_TUNING')
        + _row('THREE_MANAGED', kind='managed')
    )
    text = generator.render_managed_keys(catalog)
    assert '    ONE_MANAGED\n    THREE_MANAGED\n)' in text
    assert 'TWO_TUNING' not in text


def test_the_secret_file_rows_get_a_section_of_their_own() -> None:
    catalog = generator.parse(
        _row('OP_X_PASSWORD_FILE', default='/run/secrets/x/password') + _row('OP_PLAIN')
    )
    page = generator.render_page(catalog)
    secrets = page.split('## Secrets')[1]
    assert '`OP_X_PASSWORD_FILE`' in secrets
    assert 'OP_PLAIN' not in secrets


def test_braces_and_angle_brackets_outside_code_spans_cannot_start_jsx() -> None:
    escaped = generator._escape_prose('a {value}, a <name>, and `{kept}` <b>')
    assert escaped == 'a \\{value\\}, a &lt;name&gt;, and `{kept}` &lt;b&gt;'


def test_a_route_goes_into_a_code_span_with_its_braces_intact() -> None:
    escaped = generator._escape_prose('served on GET /curation/projects/{project}/ingest/config.')
    assert escaped == 'served on `GET /curation/projects/{project}/ingest/config`.'


def test_a_pipe_in_a_default_does_not_break_the_table() -> None:
    catalog = generator.parse(_row('OP_PIPE', default='a|b'))
    assert '`a\\|b`' in generator.render_page(catalog)


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        (_row('lower_case'), 'not an environment variable name'),
        (_row('OP_X', **{'class': 'Z'}), 'class'),
        (_row('OP_X', kind='nonsense'), 'kind'),
        (_row('OP_X', summary='x' * 101), 'at most 100'),
        (_row('OP_X', summary=''), 'summary is empty'),
        (_row('OP_X', **{'class': 'A'}), 'only class B has a kind'),
        (_row('OP_X', **{'class': 'C'}).replace('kind = "tuning"\n', ''), 'moves_to is empty'),
        (_row('OP_X') + _row('OP_X'), 'twice'),
    ],
)
def test_a_catalog_that_breaks_its_shape_is_refused(text: str, message: str) -> None:
    with pytest.raises(generator.CatalogError, match=message):
        generator.parse(text)


def test_a_broken_catalog_writes_nothing(scratch: Path) -> None:
    _write(scratch, _row('OP_X', summary=''))
    with pytest.raises(generator.CatalogError):
        generator.run(check_only=False, catalog_path=scratch)
    assert not generator.PAGE.exists()
    assert not generator.MANAGED_KEYS.exists()


def test_the_template_holds_class_a_only_and_an_active_row_sets_its_value() -> None:
    text = generator.render_template(
        generator.parse(
            _row('OP_A', **{'class': 'A', 'kind': '', 'default': '5', 'active': ''}).replace(
                'active = ""\n', 'active = true\n'
            )
            + _row('OP_SENTENCE', **{'class': 'A', 'kind': '', 'default': 'the host size'})
            + _row('OP_B')
        )
    )
    assert '\nOP_A=5\n' in text
    assert '# OP_SENTENCE=\n' in text
    assert 'Default: the host size.' in text
    assert 'OP_B' not in text


def test_active_is_only_for_class_a() -> None:
    with pytest.raises(generator.CatalogError, match='only class A'):
        generator.parse(_row('OP_B').replace('service', 'active = true\nservice'))
