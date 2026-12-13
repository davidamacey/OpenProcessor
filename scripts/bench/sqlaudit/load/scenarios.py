"""The personas of the load plan, in one tuple (plan 18 section 6.3)."""

from __future__ import annotations

from scripts.bench.sqlaudit.load import (
    account_sharing,
    labeller,
    library_person,
    project_operator,
    stream_user,
)


PERSONAS = (
    library_person.PERSONA,
    labeller.PERSONA,
    project_operator.PERSONA,
    account_sharing.PERSONA,
    stream_user.PERSONA,
)
