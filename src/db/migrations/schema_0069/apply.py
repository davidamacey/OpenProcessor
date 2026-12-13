"""The step of revision 0069 (the revision file only calls it): ``txt.near_folds`` as ``txt_search_v070.sql`` has it.

Revision 0065 installed the body of that file as it was then, and an install already at 0065 keeps that body;
this revision installs the body the file has now, the way 0065 did (one statement, as the owner of the copies;
the signature is unchanged, so the grant and the revoke stay).
"""

from __future__ import annotations

from src.db.migrations.schema_0065.apply import install_current_body


def upgrade_all() -> None:
    install_current_body()
