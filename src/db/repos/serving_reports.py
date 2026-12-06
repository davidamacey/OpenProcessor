"""``serving_reports``: the state each Triton server reports for each model (deployment data, no
row-level security). ``op.periodic.serving_inventory`` writes it; this module only reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.serving import ServingReport


if TYPE_CHECKING:
    from sqlalchemy.orm import Session


MODEL_STATES = select(ServingReport.model, ServingReport.state).distinct()
"""One row per model and state across the servers: the table holds one row per server, model and
version, so a few dozen rows at most."""


def model_states(session: Session) -> set[tuple[str, str]]:
    """``{(model, state)}`` over every server."""
    return {(model, state) for model, state in session.execute(MODEL_STATES)}
