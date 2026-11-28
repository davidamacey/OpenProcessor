"""Every word on screen, per view state, in reading order (UX audit, step A).

Collects the page title, headings, labels, button and link text, help text (what a field's
`aria-describedby` points at), tooltips (`title`), placeholders, table headers and messages
(status and alert regions) for every view state of `states.py` at each width of `--widths` (default: the seven of
`collect_controls.WIDTHS`). It checks
nothing: the vision audit reads the file for tone and consistency, so it exits non-zero only
for a view that would not open or a route with no view.

    e2e/.venv/bin/python e2e/audit/collect_words.py OUT_DIR [--route TEXT] [--widths 360,1440] [--app-url URL] [--live]

`--live` reads a running deployment (see `collect_controls.py` and `live_views.py`) instead of the
stub; it only looks, and every write the page tries is refused.

Writes `OUT_DIR/words.json` and the pictures `collect_controls.py` takes.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')

WORDS_JS = """
() => {
  const clean = (t) => (t || '').trim().replace(/\\s+/g, ' ');
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && el.checkVisibility({ visibilityProperty: true });
  };
  const describedBy = new Set();
  document.querySelectorAll('[aria-describedby]').forEach((el) =>
    el.getAttribute('aria-describedby').split(/\\s+/).forEach((id) => describedBy.add(id)));
  const kindOf = (el) => {
    const tag = el.tagName.toLowerCase();
    if (/^h[1-6]$/.test(tag) || el.getAttribute('role') === 'heading') return 'heading';
    if (el.matches('[role=status],[role=alert]')) return 'message';
    if (el.id && describedBy.has(el.id)) return 'help';
    if (tag === 'label' || tag === 'legend') return 'label';
    if (tag === 'th') return 'column';
    if (tag === 'button' || el.getAttribute('role') === 'button') return 'button';
    if (tag === 'a') return 'link';
    return '';
  };
  const out = [{ kind: 'title', element: 'document', text: clean(document.title) }];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
  for (let el = walker.currentNode; el; el = walker.nextNode()) {
    if (!(el instanceof HTMLElement) || !visible(el)) continue;
    const id = el.getAttribute('data-testid') || el.id || el.tagName.toLowerCase();
    const kind = kindOf(el);
    const text = clean(el.innerText);
    if (kind && text) out.push({ kind, element: id, text });
    const tip = clean(el.getAttribute('title'));
    if (tip) out.push({ kind: 'tooltip', element: id, text: tip });
    const hint = clean(el.getAttribute('placeholder'));
    if (hint) out.push({ kind: 'placeholder', element: id, text: hint });
    if (!kind && el.matches('p, li, td, dd, summary, small, span, div')
        && ![...el.children].some((c) => clean(c.innerText))) {
      if (text) out.push({ kind: 'text', element: id, text });
    }
  }
  return out;
}
"""


def collect_words(page: Any) -> list[dict[str, str]]:
    """Every visible word group of the page, in reading order."""
    return page.evaluate(WORDS_JS)


def analyse_words(session: Any) -> dict[str, Any]:
    return {'words': collect_words(session.page), 'failures': []}


def main(argv: list[str] | None = None, views: list[Any] | None = None) -> int:
    return collect_controls.run_audit('words', analyse_words, argv, fail_on_log=False, views=views)


if __name__ == '__main__':
    sys.exit(main())
