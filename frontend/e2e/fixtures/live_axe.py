"""axe-core on a real deployment: what to run and what counts, shared by the live tier's axe check.

axe is injected from `node_modules` (the `axe-core` devDependency), so the check is pinned and
offline. Every violation is recorded in the evidence file; only `serious` and `critical` fail
the run (the gate's bar), the rest is listed for the vision audit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


AXE_JS = Path(__file__).resolve().parents[2] / 'node_modules' / 'axe-core' / 'axe.min.js'
RUN_JS = "axe.run(document, { resultTypes: ['violations'] })"
# True once the layout has the width it was resized to: the page reflows on a resize event, and axe
# run before it would judge the old layout.
REFLOWED_JS = (
    '(width) => window.innerWidth === width && document.documentElement.clientWidth <= width'
)
BLOCKING_IMPACTS = frozenset({'serious', 'critical'})
NODES_PER_RULE = 5  # enough targets to find the element; the rule's own page lists the rest


def summarise(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The violations of one axe run: rule, impact, what it asks for and the first targets."""
    return [
        {
            'rule': v['id'],
            'impact': v['impact'],
            'help': v['help'],
            'nodes': [n['target'] for n in v['nodes'][:NODES_PER_RULE]],
            'node_count': len(v['nodes']),
        }
        for v in result['violations']
    ]


def blocking(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The findings that fail the run."""
    return [f for f in findings if f['impact'] in BLOCKING_IMPACTS]
