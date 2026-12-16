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

# Ceilings of plan 28 (docs/design/v080_rust/28_installer_process_count_plan.md, section 4). They are the count
# measured after card I1 (setup-openprocessor.sh only: 1,650 wrapped processes, 2,947 before) plus 10 %. The plan's
# end target (1,400 in all, dirname <= 5, tr <= 10, awk about 560) also needs card I2 (scripts/lib/: compose settings,
# `source "$(dirname ...)"` lines, `tr` lower-casing); the coordinator lowers these to the merged count plus 10 %
# when I2 has merged. The constants may only go down.
TOTAL_BUDGET = 1815
PER_TOOL_BUDGET = {
    'sha256sum': 3,
    'cut': 10,
    'dirname': 63,
    'tr': 128,
    'chmod': 60,
    'mkdir': 47,
    'awk': 810,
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
