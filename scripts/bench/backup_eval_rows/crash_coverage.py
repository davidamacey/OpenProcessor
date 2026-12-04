"""The restore swap's journal steps by name, and the product test that covers each one the kit cannot reach (lane EK11).

On a real stack the kit's poll lands exactly on some steps only: steps 9 to 11 end within one poll and step 5 is a
check after step 4. The crash row judges the steps it reached and names every other step here, with the product test
that kills the executor at that step on a real server. The names are the ``STEP_*`` constants of ``swap``, never
copied; a test reads every node id below against the test files, so a renamed test breaks the kit's own suite.
"""

from __future__ import annotations

from typing import Final

from src.services.backup import swap


STEP_NAMES: Final = {
    value: name.removeprefix('STEP_').lower()
    for name, value in vars(swap).items()
    if name.startswith('STEP_') and isinstance(value, int)
}
"""Journal step number to its name in ``swap`` (``STEP_SET_ASIDE`` is ``set_aside``)."""

_KILL_STATES = (
    'tests/backup/test_restore_swap.py::'
    'test_a_kill_at_each_journal_step_is_finished_by_the_next_executor_with_the_live_name_never_gone'
)
_RESUME_ON_A_SERVER = (
    'tests/backup/test_restore_swap_resume_db.py::'
    'test_a_worker_killed_at_any_step_restarts_and_the_swap_finishes_with_no_hand_on_the_database'
)
_CRASH_AFTER_ANY_STATEMENT = (
    'tests/backup/test_restore_swap.py::'
    'test_a_crash_after_any_statement_then_a_second_run_ends_like_an_uninterrupted_run'
)

COVERED_BY: Final = {
    swap.STEP_OFFLINE: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_QUIESCE: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_CLOSE: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_SET_ASIDE: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_SWITCH: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_SETTLE: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_READ_ONLY: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_RECONCILE: (_KILL_STATES, _RESUME_ON_A_SERVER),
    swap.STEP_FILES: (_KILL_STATES, _RESUME_ON_A_SERVER),
    # step 10 is terminal (nothing to resume) and step 11 is the nightly tick: a crash after any statement of the
    # whole run is the test that reaches them (swap.py, "What a kill leaves at each journal step")
    swap.STEP_OFF: (_CRASH_AFTER_ANY_STATEMENT,),
    swap.STEP_HEALTH: (_CRASH_AFTER_ANY_STATEMENT,),
}
"""Journal step number to the product test node ids (``path::test``) that kill the executor there."""


def not_reached(steps: list[int]) -> list[dict[str, object]]:
    """Each step of ``steps`` the kit did not kill exactly at, with its name and the product tests that cover it."""
    return [
        {'step': step, 'name': STEP_NAMES[step], 'covered_by': list(COVERED_BY[step])}
        for step in steps
    ]
