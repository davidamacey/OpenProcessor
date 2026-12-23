"""Press every control of every view state once, on stub data or, with `--live`, on a deployment
(UX audit, step A).

For each enabled button, link, tab, switch, checkbox and menu item it records what changed within
one second: the address, a dialog, a message (status or alert), a request, a file download, the
control's own state or the page itself. It exits non-zero when a control does nothing visible, when a console error or
a failed request follows a press, or when a dialog does not close on Escape or does not hand
focus back to the control that opened it. Text fields and selects are not pressed. Links that
leave the app are not followed. On the stub, pressing is safe because every request is answered by
the stub. With `--live` it is safe because the browser refuses every write before it leaves
(`live_views.guard_live_page`): a destructive control opens its dialog and Escape cancels it,
a button that would act at once has its write refused and is recorded as `blocked_writes` (that
counts as doing something, and the console error the app prints about the refusal is not a failure).

    e2e/.venv/bin/python e2e/audit/press_controls.py OUT_DIR [--route TEXT] [--widths 360,1440] [--app-url URL] [--live]

Writes `OUT_DIR/presses.json` at each width of `--widths` (default: the seven of
`collect_controls.WIDTHS`; each costs a full pass of presses). It takes no pictures: `collect_controls.py`
takes them, and a second set from here only cost time and raced the first for the same files.
`--resume` keeps the states a stopped run of the same build already finished (`--jobs N` shares the
views among N browsers).
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')

CHANGE_WAIT_MS = 1000
# The click itself waits for the control to stand still for two painted frames. A busy host paints few, so
# this is a bound for a control that never does, not a measure of the app.
CLICK_WAIT_MS = 45_000
ESCAPE_WAIT_MS = 1000
DESTINATION_WAIT_MS = 5000
# A cover that is not a dialog is a strip or list still loading in; it goes away in a moment or it
# is not going to, so a control under one is skipped after this long, not after a destination wait.
COVER_WAIT_MS = 1500
READ_WAIT_MS = 1000
MAX_CONTROLS = 80
# One view state gets this long. A press costs up to three seconds on a busy host, so an
# unbounded view (80 controls, a reopen after each page it leaves) once held a 96-state run for
# the whole 90 minutes it was given and left nothing behind.
STATE_BUDGET_S = 240.0
BUDGET_SKIPPED = 'the time budget of this view state ran out'
# Repeats of one kind (the cards of a list, each a link to its own page) are pressed for the first
# SAMPLE_HEAD and the last; the others are recorded as sampled, never dropped.
SAMPLE_HEAD = 3
SAMPLED_PREFIX = 'sampled: same kind as '
NOT_PRESSED = frozenset({'textbox', 'combobox', 'option'})
# A landmark or grouping role names a part of the page, not an act: MapLibre's canvas is
# role=region (maplibre-gl 6.20 `Map` constructor: aria-label "Map", tabindex 0) and is panned
# and zoomed, which a press does not do. A `list` and its `listitem`s are the containers of the controls that
# are pressed (a drag-and-drop zone makes both tab stops, and pressing the middle of one presses the
# control that lies there). WAI-ARIA 1.2, landmark roles
# (w3.org/TR/wai-aria-1.2/#landmark_roles) and `group`/`toolbar`.
LANDMARK_ROLES = frozenset(
    {
        'region',
        'main',
        'navigation',
        'banner',
        'complementary',
        'contentinfo',
        'form',
        'search',
        'group',
        'toolbar',
        'list',
        'listitem',
    }
)

WATCH_JS = """
() => {
  if (window.__audit) return;
  const audit = { mutations: 0, requests: 0, pending: 0 };
  window.__audit = audit;
  new MutationObserver((m) => { audit.mutations += m.length; })
    .observe(document.documentElement, { subtree: true, childList: true, attributes: true,
                                         characterData: true });
  const fetch0 = window.fetch;
  window.fetch = function (...a) {
    audit.requests += 1; audit.pending += 1;
    return fetch0.apply(this, a).finally(() => { audit.pending -= 1; });
  };
  const send0 = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (...a) {
    audit.requests += 1; audit.pending += 1;
    this.addEventListener('loadend', () => { audit.pending -= 1; });
    return send0.apply(this, a);
  };
}
"""

SNAPSHOT_JS = """
() => ({
  mutations: window.__audit ? window.__audit.mutations : -1,
  requests: window.__audit ? window.__audit.requests : -1,
  href: location.href,
  dialogs: [...document.querySelectorAll('[role=dialog],[role=alertdialog],dialog[open]')]
    .filter((d) => d.checkVisibility()).length,
  messages: [...document.querySelectorAll('[role=status],[role=alert],[aria-live]:not([aria-live=off])')]
    .map((m) => (m.innerText || '').trim()).filter(Boolean).join('|'),
})
"""

OWN_STATE_JS = """
(el) => JSON.stringify([
  el.getAttribute('aria-expanded'), el.getAttribute('aria-pressed'),
  el.getAttribute('aria-selected'), el.getAttribute('aria-checked'), el.getAttribute('aria-current'),
  el.disabled, el.checked, el.className, (el.innerText || '').trim(),
])
"""

# What covers the middle of a control: null when nothing does, else the covering element's test id
# (or its tag) and whether it is a dialog or overlay, which stays until it is closed. A cover that
# is not one (a strip still loading in) goes away by itself.
COVERED_JS = """
(el) => {
  el.scrollIntoView({ block: 'center', inline: 'center' });
  const r = el.getBoundingClientRect();
  const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
  if (!hit || el.contains(hit)) return null;
  const named = hit.closest('[data-testid]');
  return {
    by: named ? named.getAttribute('data-testid') : hit.tagName.toLowerCase(),
    overlay: !!hit.closest('[role=dialog], [role=alertdialog], [aria-modal=true], dialog'),
  };
}
"""

# A screen is loaded when its main region has words in it, or it has a heading.
DESTINATION_JS = """
() => {
  const main = document.querySelector('main, [role=main]');
  return (!!main && (main.innerText || '').trim().length > 0) || !!document.querySelector('h1');
}
"""

CHOSEN_ROLES = frozenset({'radio', 'tab', 'menuitemradio'})
# Pressing the option that is already chosen changes nothing, by design. So does pressing the one
# pressed button of a group of pressed/unpressed buttons that stand for one choice (an editor's
# tools): exactly one of them is pressed, and a lone toggle (which turns itself off) is not that.
CHOSEN_JS = """
(el) => {
  if (el.checked === true || ['aria-checked', 'aria-selected'].some((a) => el.getAttribute(a) === 'true'))
    return true;
  if (el.getAttribute('aria-pressed') !== 'true') return false;
  const group = el.closest('[role=group], [role=toolbar], [role=radiogroup]');
  if (!group) return false;
  const choices = [...group.querySelectorAll('[aria-pressed]')];
  return choices.length > 1 && choices.filter((c) => c.getAttribute('aria-pressed') === 'true').length === 1;
}
"""

# The `<details>` a heading (`<summary>`) opens and shuts: null for any other control.
SECTION_OPEN_JS = (
    "(el) => (el.tagName === 'SUMMARY' && el.parentElement ? el.parentElement.open : null)"
)
SECTION_REOPEN_JS = '(el) => { el.parentElement.open = true; }'
DISABLED_NOW_JS = "(el) => el.disabled === true || el.getAttribute('aria-disabled') === 'true'"
FOCUS_ON_A_CONTROL_JS = (
    '() => !!document.activeElement && document.activeElement !== document.body '
    '&& document.activeElement !== document.documentElement'
)
FOCUS_BACK_JS = '(el) => document.activeElement === el || el.contains(document.activeElement)'

SIGNATURE_JS = """
(el) => ({
  tag: el.tagName,
  testid: el.dataset.testid || '',
  imageId: el.dataset.imageId || '',
  href: el.getAttribute('href') || '',
})
"""
# The opener, or its re-drawn twin: a screen that is left and returned to draws its controls again,
# and the new element has no audit tag.
TWIN_FOCUS_JS = """
(sig) => {
  const a = document.activeElement;
  return !!a && a.tagName === sig.tag && (a.dataset.testid || '') === sig.testid
    && (a.dataset.imageId || '') === sig.imageId && (a.getAttribute('href') || '') === sig.href;
}
"""

CHANGED_JS = """
(before) => {
  const a = window.__audit;
  if (!a) return true;
  const dialogs = [...document.querySelectorAll('[role=dialog],[role=alertdialog],dialog[open]')]
    .filter((d) => d.checkVisibility()).length;
  return a.mutations > before.mutations || a.requests > before.requests
    || location.href !== before.href || dialogs !== before.dialogs;
}
"""


def _same_address(a: str, b: str) -> bool:
    return urlparse(a)[:5] == urlparse(b)[:5]


def _opens_another_screen(current: str, href: str) -> bool:
    return bool(href) and _path(urljoin(current, href)) != _path(current)


def _path(url: str) -> str:
    return urlparse(url).path


def press_failures(record: dict[str, Any], *, expects_failures: bool = False) -> list[str]:
    """The failing conditions of step A that one press record meets.

    A press that opens another screen is judged by that screen having loaded: the requests it
    makes are the audit of that screen, answered by its own stub, not by this view's.
    `expects_failures` is for a state that shows a failure on purpose (failed requests are its
    point).
    """
    where = f'{record["role"]} {record["element"]} ({record["name"]})'
    found = []
    if record['skipped']:
        return found
    if not record['changed']:
        found.append(f'{where}: does nothing visible')
    if record['left_screen']:
        if not record['destination_loaded']:
            found.append(f'{where}: its destination shows nothing')
    elif not expects_failures:
        found += [f'{where}: {f} after the press' for f in record['new_log_failures']]
    if record['dialog_opened']:
        if not record['closed_on_escape']:
            found.append(f'{where}: its dialog does not close on Escape')
        elif not record['focus_returned']:
            found.append(f'{where}: focus does not return after its dialog closes')
    return found


def _gone_now(target: Any) -> str:
    """Why `target` cannot be pressed on the page as it is now, or ''. The page now, not the reading
    from before the first press: an earlier press can disable a control (a save button once the form
    is incomplete) or hide it (the section it sits in shut), and neither can be clicked."""
    if target.evaluate(DISABLED_NOW_JS):
        return 'disabled'
    if not target.is_visible():
        return 'hidden: an earlier press shut or removed what it sits in'
    return ''


def _skip_reason(page: Any, target: Any, control: dict[str, Any]) -> str:
    """Why `control` is not pressed now, or '' when it is pressed."""
    if not control['enabled'] or control['role'] in NOT_PRESSED:
        return 'disabled' if not control['enabled'] else 'a field, not pressed'
    gone = _gone_now(target)
    if gone:
        return gone
    href = target.get_attribute('href') or ''
    if (
        href.startswith(('http://', 'https://'))
        and urlparse(href).netloc != urlparse(page.url).netloc
    ):
        return 'leaves the app'
    if control['role'] in LANDMARK_ROLES:
        return 'a landmark or group: a surface to pan or read, not a control to press'
    if control.get('scroll_region'):
        return 'a scroll region: a tab stop so the keyboard can scroll it, not an act'
    # Pressed now, not when the controls were collected: an earlier press (a box on the photo)
    # can have chosen this row since.
    pressed_now = target.get_attribute('aria-pressed') == 'true'
    if (control['role'] in CHOSEN_ROLES or pressed_now) and target.evaluate(CHOSEN_JS):
        return 'already chosen'
    cover = target.evaluate(COVERED_JS)
    if cover and not cover['overlay']:
        # Not a dialog: a strip or list still loading in. Press once it has settled.
        with contextlib.suppress(collect_controls.PlaywrightError):
            page.wait_for_function(
                f'([el]) => !({COVERED_JS.strip()})(el)',
                arg=[target.element_handle()],
                timeout=COVER_WAIT_MS,
            )
        cover = target.evaluate(COVERED_JS)
    if cover:
        return f'covered by another element ({cover["by"]}: an open dialog or overlay)'
    return ''


def _press_one(page: Any, control: dict[str, Any], log: Any) -> dict[str, Any]:
    record: dict[str, Any] = {k: control[k] for k in ('audit_id', 'element', 'role', 'name')} | {
        'skipped': '',
        'changed': False,
        'address_changed': False,
        'fragment_changed': False,
        'left_screen': False,
        'destination_loaded': None,
        'dialog_opened': False,
        'closed_on_escape': None,
        'focus_returned': None,
        'message': '',
        'own_state_changed': False,
        'requests': 0,
        'download': '',
        'blocked_writes': [],
        'new_log_failures': [],
        'left_screen_gaps': [],
    }
    target = page.locator(f'[data-audit-id="{control["audit_id"]}"]')
    if target.count() != 1:
        record['skipped'] = 'the control is gone from the page'
        return record
    skip = _skip_reason(page, target, control)
    if skip:
        record['skipped'] = skip
        return record
    href = target.get_attribute('href') or ''
    before = page.evaluate(SNAPSHOT_JS)
    own_before = own_state(target)
    twin = target.evaluate(SIGNATURE_JS)
    section_was_open = target.evaluate(SECTION_OPEN_JS) is True
    log_before = len(log.failures())
    gaps_before = len(log.stub_gaps)
    blocked_before = len(log.blocked_writes)
    choosers: list[Any] = []  # a file field opens the browser's chooser, which is not on the page

    def on_chooser(chooser: Any) -> None:
        choosers.append(chooser)

    page.on('filechooser', on_chooser)
    # A link with a `download` attribute hands the file to the browser: the page does not change
    # and the app makes no request, but the person gets a file.
    downloads: list[Any] = []

    def on_download(download: Any) -> None:
        downloads.append(download)

    page.on('download', on_download)
    target.click(timeout=CLICK_WAIT_MS)
    if control['role'] == 'link' and _opens_another_screen(page.url, href):
        # A client-side router moves the address after it has loaded the next screen.
        with contextlib.suppress(collect_controls.PlaywrightError):
            page.wait_for_function(
                '(from) => location.href !== from', arg=before['href'], timeout=DESTINATION_WAIT_MS
            )
    with contextlib.suppress(collect_controls.PlaywrightError):  # a timeout is the finding
        page.wait_for_function(CHANGED_JS, arg=before, timeout=CHANGE_WAIT_MS)
    with contextlib.suppress(collect_controls.PlaywrightError):  # the log must hold the answers
        page.wait_for_function(
            '() => !window.__audit || window.__audit.pending <= 0', timeout=CHANGE_WAIT_MS
        )
    after = page.evaluate(SNAPSHOT_JS)
    page.remove_listener('filechooser', on_chooser)
    page.remove_listener('download', on_download)
    record['download'] = _end_downloads(downloads)
    record['address_changed'] = not _same_address(before['href'], after['href'])
    # A link to a section of the same page (`#endpoints`) moves the address only after the `#` and
    # scrolls: the person sees the section, the address bar shows where they are.
    record['fragment_changed'] = not record['address_changed'] and before['href'] != after['href']
    record['left_screen'] = _path(before['href']) != _path(after['href'])
    if record['left_screen']:
        record['destination_loaded'] = _destination_loaded(page)
        record['left_screen_gaps'] += log.park_gaps(gaps_before)
    record['dialog_opened'] = after['dialogs'] > before['dialogs']
    record['message'] = after['messages'] if after['messages'] != before['messages'] else ''
    record['requests'] = after['requests'] - before['requests']
    record['own_state_changed'] = own_state(target) != own_before
    record['blocked_writes'] = log.blocked_writes[blocked_before:]
    record['changed'] = any(
        (
            after['mutations'] > before['mutations'],
            record['requests'],
            record['address_changed'],
            record['fragment_changed'],
            record['dialog_opened'],
            record['message'],
            record['own_state_changed'],
            record['blocked_writes'],
            choosers,
            record['download'],
        )
    )
    record['new_log_failures'] = _failures_after(log, log_before, bool(record['blocked_writes']))
    if section_was_open:
        _reopen_section(target)
    if record['dialog_opened']:
        if record['left_screen']:
            # The destination's late reads (a viewer's neighbours) are in before it is closed; the
            # view's own reads when it is shown again are its own and stay in `stub_gaps`.
            record['left_screen_gaps'] += log.park_gaps(gaps_before)
        _close_with_escape(page, target, record, before['dialogs'], twin)
    return record


def _reopen_section(target: Any) -> None:
    """Open again the section whose heading was just pressed shut. The controls collected from
    inside it are still to be pressed, and a shut section hides them."""
    with contextlib.suppress(collect_controls.PlaywrightError):
        if target.evaluate(SECTION_OPEN_JS) is False:
            target.evaluate(SECTION_REOPEN_JS)


def _end_downloads(downloads: list[Any]) -> str:
    """The file name the browser offered for the downloads a press started ('' for none). The file
    itself is not wanted, so each download is cancelled (Playwright's `Download.cancel`)."""
    for download in downloads:
        with contextlib.suppress(collect_controls.PlaywrightError):
            download.cancel()
    return ', '.join(d.suggested_filename for d in downloads)


def _failures_after(log: Any, before: int, write_refused: bool) -> list[str]:
    """What the log gained since `before`. When the live guard refused a write, the app's own console
    error about it is the guard's doing, not a finding."""
    gained = log.failures()[before:]
    if write_refused:
        return [f for f in gained if not f.startswith('console:')]
    return gained  # type: ignore[no-any-return]


def own_state(target: Any) -> str | None:
    """The control's own attributes and text; None once it has left the page.

    A client-side router changes the address first and replaces the page a moment later, so a
    control can vanish between two reads of it; that must not wait out the page's timeout.
    """
    try:
        return target.evaluate(OWN_STATE_JS, timeout=READ_WAIT_MS)
    except collect_controls.PlaywrightError:
        return None


def focus_is_back(target: Any, wait_ms: int = 0, twin: dict[str, str] | None = None) -> bool:
    """Whether focus is on `target` (or inside it), waiting up to `wait_ms` for a screen that puts it
    back only after its next render (a grid or map re-drawn when its dialog closes). With a `twin`
    signature, the opener drawn again (a new element) counts too."""
    page = target.page
    try:
        handle = target.element_handle(timeout=READ_WAIT_MS)
    except collect_controls.PlaywrightError:
        handle = None
    if handle is None and twin is None:
        return False
    if handle is not None and _wait(page, FOCUS_BACK_JS, handle, wait_ms):
        return True
    return twin is not None and _wait(page, TWIN_FOCUS_JS, twin, wait_ms)


def _wait(page: Any, script: str, arg: Any, wait_ms: int) -> bool:
    if wait_ms <= 0:
        return bool(page.evaluate(script, arg))
    try:
        page.wait_for_function(script, arg=arg, timeout=wait_ms)
    except collect_controls.PlaywrightError:
        return False
    return True


def _destination_loaded(page: Any) -> bool:
    try:
        page.wait_for_function(DESTINATION_JS, timeout=DESTINATION_WAIT_MS)
    except collect_controls.PlaywrightError:
        return False
    return True


def _close_with_escape(
    page: Any, target: Any, record: dict[str, Any], dialogs_before: int, twin: dict[str, str]
) -> None:
    page.keyboard.press('Escape')
    try:
        # Back to the dialogs that were open before the press (the photo viewer is one itself).
        page.wait_for_function(
            "(n) => [...document.querySelectorAll('[role=dialog],[role=alertdialog],dialog[open]')]"
            '.filter((d) => d.checkVisibility()).length <= n',
            arg=dialogs_before,
            timeout=ESCAPE_WAIT_MS,
        )
        record['closed_on_escape'] = True
    except collect_controls.PlaywrightError:
        record['closed_on_escape'] = False
        return
    if record['left_screen']:
        # The opener went with the screen it was on: the next screen owns this dialog, and focus
        # must be on one of its controls, not dropped on the page.
        record['focus_returned'] = _wait(page, FOCUS_ON_A_CONTROL_JS, None, ESCAPE_WAIT_MS)
        return
    record['focus_returned'] = focus_is_back(target, wait_ms=ESCAPE_WAIT_MS, twin=twin)


def _retag(page: Any, controls: list[dict[str, Any]]) -> None:
    """Point `controls` at the elements now on the page. The page replaced some of them (a toolbar
    drawn again after "Select all", a screen opened afresh), and a tag is only an index into one
    reading of the page, so the page is read again and each control takes the next unclaimed
    element with the same role and name. A control with no twin gets tag -1 (gone)."""
    fresh = collect_controls.inspect_page(page, lean=True)['controls']
    for control in controls:
        key = (control['role'], control['name'])
        twin = next((f for f in fresh if (f['role'], f['name']) == key), None)
        control['audit_id'] = -1 if twin is None else twin['audit_id']
        if twin is not None:
            fresh.remove(twin)


def sampled_repeats(controls: list[dict[str, Any]]) -> dict[int, int]:
    """The controls left unpressed as repeats of one kind: position in `controls` -> audit id of
    the first of their kind.

    A kind is the same role with the same test id (`element` is `tag[testid]`; a descriptor made
    of a class name stands for no kind, since a sidebar's links share one). It needs more than
    SAMPLE_HEAD + 1 members to be sampled: the first SAMPLE_HEAD and the last are always pressed.
    """
    kinds: dict[tuple[str, str], list[int]] = {}
    for position, control in enumerate(controls):
        if '[' in control['element']:
            kinds.setdefault((control['element'], control['role']), []).append(position)
    sampled: dict[int, int] = {}
    for members in kinds.values():
        if len(members) > SAMPLE_HEAD + 1:
            first = controls[members[0]]['audit_id']
            sampled |= dict.fromkeys(members[SAMPLE_HEAD:-1], first)
    return sampled


def _sampled(control: dict[str, Any], same_as: int) -> dict[str, Any]:
    """The record of a repeat that was not pressed because others of its kind were."""
    return _not_pressed(control) | {'skipped': f'{SAMPLED_PREFIX}{same_as}'}


def _not_pressed(control: dict[str, Any]) -> dict[str, Any]:
    """The record of a control the view state's time budget ran out before."""
    return {k: control[k] for k in ('audit_id', 'element', 'role', 'name')} | {
        'skipped': BUDGET_SKIPPED,
        'changed': False,
        'left_screen': False,
        'dialog_opened': False,
        'new_log_failures': [],
    }


def budget_failures(records: list[dict[str, Any]], budget_s: float) -> list[str]:
    """One finding when the budget cut a view state short: "every press does something" cannot be
    claimed for controls that were not pressed, and a slow view must be named, not waited out."""
    left = [r for r in records if r['skipped'] == BUDGET_SKIPPED]
    if not left:
        return []
    first = left[0]
    message = (
        f'press budget of {budget_s:.0f} s ran out: {len(left)} of {len(records)} controls were '
        f'not pressed (first: {first["role"]} {first["element"]} ({first["name"]}))'
    )
    return [message]


def press_all(
    page: Any,
    log: Any,
    reopen: Callable[[], tuple[Any, Any]] | None = None,
    max_controls: int = MAX_CONTROLS,
    budget_s: float = STATE_BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
) -> list[dict[str, Any]]:
    """Press each control of `page` once, for at most `budget_s` seconds (the controls left when it
    runs out are recorded as not pressed, see `budget_failures`). `reopen` gives back a fresh
    `(page, log)` of the same state; it is used after a press that left the page or left a dialog
    open."""
    deadline = clock() + budget_s
    page.evaluate(WATCH_JS)
    start_url = page.url
    controls = collect_controls.inspect_page(page, lean=True)['controls']
    sampled = sampled_repeats(controls)
    # The cap counts presses: a sampled repeat costs nothing and is still recorded.
    to_press = [p for p in range(len(controls)) if p not in sampled][:max_controls]
    controls = controls[: (to_press[-1] + 1) if to_press else 0]
    records = []
    for position, control in enumerate(controls):
        if position in sampled:
            records.append(_sampled(control, sampled[position]))
            continue
        if clock() >= deadline:
            records += [
                _sampled(c, sampled[i]) if i in sampled else _not_pressed(c)
                for i, c in enumerate(controls[position:], start=position)
            ]
            break
        if page.locator(f'[data-audit-id="{control["audit_id"]}"]').count() != 1:
            _retag(page, controls[position:])
        started = time.monotonic()
        record = _press_one(page, control, log)
        records.append(record)
        left_page = (
            record['address_changed']
            or record['closed_on_escape'] is False
            or not _same_address(page.url, start_url)
        )
        pressed_at = time.monotonic()
        if left_page and reopen is not None:
            page, log = reopen()
            page.evaluate(WATCH_JS)
            _retag(page, controls[position + 1 :])
            # In live mode: the navigation and each wait of the screen, so a slow reopen shows which.
            record['reopen_parts_ms'] = dict(log.open_ms)
        # Where a slow view's time went: the press, and the page opened again after it.
        record['reopen_ms'] = round((time.monotonic() - pressed_at) * 1000)
        record['elapsed_ms'] = round((time.monotonic() - started) * 1000)
    return records


def analyse_presses(session: Any) -> dict[str, Any]:
    def reopen() -> tuple[Any, Any]:
        session.reopen()
        return session.page, session.log

    records = press_all(session.page, session.log, reopen)
    return {
        'presses': records,
        'sampled': sum(r['skipped'].startswith(SAMPLED_PREFIX) for r in records),
        'failures': [
            f for r in records for f in press_failures(r, expects_failures=session.state.quiet)
        ]
        + budget_failures(records, STATE_BUDGET_S),
    }


def main(argv: list[str] | None = None, views: list[Any] | None = None) -> int:
    return collect_controls.run_audit(
        'presses',
        analyse_presses,
        argv,
        fail_on_log=False,
        views=views,
        pictures=False,
    )


if __name__ == '__main__':
    sys.exit(main())
