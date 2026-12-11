"""``--skip STAGE`` of the ingest clients: the stages one run leaves out of the project's processing choice.

The server narrows the project's choice by the ``stages`` the request carries (``false`` for each stage
skipped, and the stages that need it go too); a run cannot add a stage the choice has off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.processing_choice import STAGES


if TYPE_CHECKING:
    import argparse


def add_skip_argument(parser: argparse.ArgumentParser) -> None:
    """``--skip STAGE`` (repeatable)."""
    parser.add_argument(
        '--skip',
        action='append',
        default=[],
        choices=STAGES,
        metavar='STAGE',
        help='Leave a stage out of this run (repeatable): ' + ', '.join(STAGES) + '. The stages '
        'that need it are left out too; a stage the project has off cannot be turned on here.',
    )


def skipped_stages(args: argparse.Namespace) -> dict[str, bool]:
    """The ``stages`` field of a request: ``false`` for each stage skipped (empty when none)."""
    return dict.fromkeys(args.skip, False)
