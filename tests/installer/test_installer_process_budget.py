"""The processes one install starts (plan 28, card I1): a speed budget, not a behaviour test.

The installer tests run the script about 430 times per offline pass, so each external command it starts inside a
loop is paid hundreds of times. One full install on the shimmed host, with every hot tool wrapped to log its argv
(``Shimmed.wrap_argv_loggers``), must stay under these counts. The constants may only go down.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from installer_harness import install


if TYPE_CHECKING:
    from installer_harness import Shimmed

WRAPPED = [
    'awk',
    'cat',
    'chmod',
    'cp',
    'cut',
    'dirname',
    'grep',
    'mkdir',
    'mktemp',
    'mv',
    'sed',
    'sha256sum',
    'tr',
]

# Ceilings of plan 28 (docs/design/v080_rust/28_installer_process_count_plan.md, section 4): the count measured on
# the merged tree after cards I1 and I2 and the follow-up (900 wrapped processes: 2,947 before the plan) plus 10 %,
# rounded up, and under the plan's 1,400. The constants may only go down.
TOTAL_BUDGET = 990
PER_TOOL_BUDGET = {
    'sha256sum': 3,
    'cut': 7,
    'dirname': 7,
    'tr': 29,
    'chmod': 50,
    'mkdir': 47,
    'awk': 150,
}


def test_install_stays_within_the_process_budget(shimmed: Shimmed) -> None:
    shimmed.wrap_argv_loggers(WRAPPED)
    result = install(shimmed)
    assert result.returncode == 0, result.stderr[-3000:]
    counts = Counter(
        line.split(' ', 1)[0] for line in shimmed.log_lines() if line.split(' ', 1)[0] in WRAPPED
    )
    total = sum(counts.values())
    report = f'{total} wrapped processes: {dict(counts.most_common())}'
    assert total <= TOTAL_BUDGET, report
    for tool, budget in PER_TOOL_BUDGET.items():
        assert counts[tool] <= budget, f'{tool}: {counts[tool]} > {budget}; {report}'
