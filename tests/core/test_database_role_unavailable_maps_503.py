"""A database role whose password file the process does not hold answers 503, not a bare 500.

The request process holds only the roles it needs (least privilege). If a path reaches a role it
lacks, the client gets a typed refusal that names the variable, never the file path.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.app.factory import create_app
from src.config.database import DatabaseConfigError


def test_an_unreadable_role_password_is_a_typed_503_naming_the_variable() -> None:
    application = create_app()

    @application.get('/__role_missing')
    def missing() -> None:
        raise DatabaseConfigError(
            'OP_DB_VECTOR_PASSWORD_FILE',
            'the password file /run/secrets/op_pg/vector_password cannot be read (FileNotFoundError)',
        )

    response = TestClient(application, raise_server_exceptions=False).get('/__role_missing')

    assert response.status_code == 503
    body = response.json()
    assert body['code'] == 'database_role_unavailable'
    assert 'OP_DB_VECTOR_PASSWORD_FILE' in body['detail']
    assert '/run/secrets' not in response.text
