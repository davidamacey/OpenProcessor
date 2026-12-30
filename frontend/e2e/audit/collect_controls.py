"""Control inventory of every view state (UX audit, step A).

For every view and state of `states.py`, at each width of `--widths` (default: 360, 430, 768, 1024,
1440, 1920 and 2560 px, from a phone to a large screen): a full-page picture, and every
button, link, input, tab and menu item with its role, visible label, accessible name, tooltip,
size, enabled state and whether its text is clipped; whether the page scrolls sideways; console
errors and failed requests. It exits non-zero when a control has no accessible name, an
icon-only control has no tooltip, a target is under 24 px, text is clipped, the page scrolls
sideways at any width, a main act or kit control is under 44 px on a phone or tablet (up to
1024 px, where the pass emulates touch), a view with no entry exists, or a request or the
console failed.

Run from `frontend/` with the e2e environment:

    e2e/.venv/bin/python e2e/audit/collect_controls.py OUT_DIR [--route TEXT] [--widths 360,1440] [--app-url URL] [--live]

`E2E_APP_URL` (or `--app-url`) points at a built app served by `vite preview`; without it the app
is built and served here. `OUT_DIR` gets `controls.json` and `<view>/<state>-<width>.png`.
Destructive controls are never pressed here; this script only looks.

`--live` audits a running deployment instead of the stub: `--app-url` (or `E2E_APP_URL`) is then
required and is the deployment's Cropwright, the owner signs in as `fixtures/live_auth.py` says, and the views are every route of the app with ids read from the
deployment (see `live_views.py`). A route that needs an id the deployment cannot give is a failure.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import importlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError, sync_playwright


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module(
    'states'
)  # a script, not a package: its folder is put on the path above
live_views = importlib.import_module('live_views')


# One width per kind of screen: a small phone, a large phone, a tablet upright and across, a
# laptop, a desktop monitor and a large one. Any width may be asked for with `--widths`.
WIDTHS = (360, 430, 768, 1024, 1440, 1920, 2560)
MIN_WIDTH_PX = 320
MAX_WIDTH_PX = 7680
# Up to here the audit's browser is a touch screen (`pointer: coarse`, `hover: none`): phones and
# tablets, whose pointer is a finger. A laptop is a mouse even when its screen also takes touch.
TOUCH_MAX = 1024
MIN_TARGET_PX = 24
# A finger target: WCAG 2.5.5 (Target Size, AAA) and Apple's Human Interface Guidelines give 44 px;
# Material Design gives 48 dp. The kit takes the 44 px the first two agree on.
TOUCH_TARGET_PX = 44
MAX_CAPTURE_PX = 8000  # the tallest picture of a scroll container
IMAGE_WAIT_MS = 5000
FOCUS_TABS = 4
OPEN_ATTEMPTS = 2
STUB_GAP_STATUS = 501  # the harness stub's answer to a request nobody registered
VIEWPORT_HEIGHT = 1000
NAV_TIMEOUT_MS = 20_000

INSPECT_JS = """
(lean) => {
  const SELECTOR = [
    'button', 'a[href]', 'input:not([type=hidden])', 'select', 'textarea', 'summary',
    '[role=button]', '[role=link]', '[role=tab]', '[role=menuitem]', '[role=menuitemradio]',
    '[role=menuitemcheckbox]', '[role=checkbox]', '[role=radio]', '[role=switch]',
    '[role=combobox]', '[role=option]', '[tabindex]:not([tabindex="-1"])',
  ].join(',');
  const text = (el) => (el ? (el.innerText || el.textContent || '').trim().replace(/\\s+/g, ' ') : '');
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && el.checkVisibility({ visibilityProperty: true });
  };
  const ids = (el, attr) =>
    (el.getAttribute(attr) || '').split(/\\s+/).filter(Boolean)
      .map((id) => text(document.getElementById(id))).filter(Boolean).join(' ');
  // Text a screen reader hears but nobody sees (`sr-only`, the router's announcer): a one-pixel box
  // or a clipped one. Its text is meant to be wider than its box.
  const visuallyHidden = (el) => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return (r.width <= 1 && r.height <= 1) || cs.clip.replace(/[ px]/g, '') === 'rect(0,0,0,0)'
      || cs.clipPath === 'inset(50%)';
  };
  const labelOf = (el) => {
    const own = el.labels && el.labels.length ? text(el.labels[0]) : '';
    return own || text(el);
  };
  const nameOf = (el) =>
    ids(el, 'aria-labelledby') || (el.getAttribute('aria-label') || '').trim() || labelOf(el)
    || (el.querySelector('img[alt]')?.getAttribute('alt') || '').trim()
    || text(el.querySelector('svg title')) || (el.getAttribute('title') || '').trim();
  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'input') return el.type === 'checkbox' || el.type === 'radio' ? el.type : 'textbox';
    return { select: 'combobox', textarea: 'textbox', summary: 'button' }[tag] || tag;
  };
  const describe = (el) => {
    const tag = el.tagName.toLowerCase();
    const id = el.getAttribute('data-testid') || el.id;
    return id ? `${tag}[${id}]` : `${tag}.${(el.className && el.className.baseVal === undefined ? el.className : '').toString().split(/\\s+/)[0]}`;
  };
  // UX rule 6.2: text is cut only with an ellipsis and a tooltip that carries the whole text. A
  // tooltip on the element or an ancestor that holds the text meets it. A drawing surface
  // (role=application: the image editor's canvas) clips its picture by design, not text.
  const tooltipped = (el) => {
    const holder = el.closest('[title]');
    return !!holder && holder.getAttribute('title').includes(text(el));
  };
  const clipped = (el) => {
    // A field scrolls its value; focusing it shows the rest.
    if (el.matches('input, textarea, select')) return false;
    const cs = getComputedStyle(el);
    const ellipsis = cs.textOverflow === 'ellipsis';
    const hides = cs.overflowX === 'hidden' || cs.overflowX === 'clip' || ellipsis;
    if (!hides || el.scrollWidth <= el.clientWidth + 1) return false;
    return !(el.getAttribute('role') === 'application' || (ellipsis && tooltipped(el)));
  };
  // A ::before or ::after laid over the control widens what a finger hits without widening its
  // box. The reach is what the browser answers to for points around the control.
  const REACH_PX = 24;
  const pseudoReach = (el) => {
    const stretches = ['::before', '::after'].some((p) => {
      const cs = getComputedStyle(el, p);
      return cs.content !== 'none' && cs.content !== 'normal'
        && (cs.position === 'absolute' || cs.position === 'fixed');
    });
    if (!stretches) return null;
    el.scrollIntoView({ block: 'center', inline: 'center' });
    const b = el.getBoundingClientRect();
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const top = Math.max(0, Math.floor(b.top) - REACH_PX);
    const bottom = Math.min(window.innerHeight, Math.ceil(b.bottom) + REACH_PX);
    const left = Math.max(0, Math.floor(b.left) - REACH_PX);
    const right = Math.min(window.innerWidth, Math.ceil(b.right) + REACH_PX);
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        const hit = document.elementFromPoint(x + 0.5, y + 0.5);
        if (hit && el.contains(hit)) {
          x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1);
          y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1);
        }
      }
    }
    return x1 > x0 ? { width: x1 - x0, height: y1 - y0 } : null;
  };
  // A box that scrolls and is in the tab order only so the keyboard can scroll it (axe's
  // `scrollable-region-focusable`): a section, group or region, not something to press.
  const NATIVE = 'button, a[href], input, select, textarea, summary, [role=button], [role=link], '
    + '[role=tab], [role=menuitem], [role=menuitemradio], [role=menuitemcheckbox], [role=checkbox], '
    + '[role=radio], [role=switch], [role=combobox], [role=option], [role=listbox]';
  const scrollRegion = (el) => {
    if (el.matches(NATIVE) || !el.matches('[tabindex]:not([tabindex="-1"])')) return false;
    const cs = getComputedStyle(el);
    return ['auto', 'scroll'].includes(cs.overflowX) || ['auto', 'scroll'].includes(cs.overflowY);
  };
  // An `inert` branch (the page under a dialog overlay) cannot be reached or pressed.
  const controls = [...document.querySelectorAll(SELECTOR)]
    .filter((el) => visible(el) && !el.closest('[inert]')).map((el, index) => {
    el.setAttribute('data-audit-id', String(index));
    // Pressing needs only what it acts on; the measurements below (boxes, styles, the pixel scan of
    // a stretched target) cost more the more controls a page has and are the look audit's.
    if (lean) {
      return {
        audit_id: index,
        element: describe(el),
        role: roleOf(el),
        name: nameOf(el),
        scroll_region: scrollRegion(el),
        pressed: el.getAttribute('aria-pressed') === 'true',
        enabled: !(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      };
    }
    const own = el.getBoundingClientRect();
    // Pressing a field's label presses the field, so the target is the larger of the two boxes.
    const wrap = el.labels && el.labels[0] && visible(el.labels[0])
      ? el.labels[0].getBoundingClientRect() : own;
    let r = wrap.width * wrap.height > own.width * own.height ? wrap : own;
    const cs = getComputedStyle(el);
    // A link that is most of a list row is pressed as the whole row, not as its line of text.
    const row = el.tagName === 'A' ? el.closest('li, tr, [role=listitem]') : null;
    const rowBlock = !!row && text(row).length > 0 && text(el).length >= text(row).length * 0.5;
    if (rowBlock) r = row.getBoundingClientRect();
    const reach = rowBlock ? null : pseudoReach(el);
    if (reach && reach.width * reach.height > r.width * r.height) r = reach;
    const label = labelOf(el);
    return {
      audit_id: index,
      element: describe(el),
      role: roleOf(el),
      label,
      name: nameOf(el),
      tooltip: (el.getAttribute('title') || ids(el, 'aria-describedby')
        || el.getAttribute('data-tooltip') || '').trim(),
      icon_only: !label && !!el.querySelector('svg, img'),
      inline_link: el.tagName === 'A' && cs.display === 'inline' && !rowBlock,
      main_act: el.classList.contains('btn-primary') || el.classList.contains('btn-danger')
        || (el.tagName === 'BUTTON' && el.getAttribute('type') === 'submit'),
      // A control drawn by the kit's control classes: the one implementation of the 44 px rule.
      kit_control: ['btn', 'btn-sm', 'select', 'select-sm', 'input', 'input-sm']
        .some((c) => el.classList.contains(c)),
      scroll_region: scrollRegion(el),
      pressed: el.getAttribute('aria-pressed') === 'true',
      hover_only: !el.checkVisibility({ opacityProperty: true }),
      visually_hidden: visuallyHidden(el),
      // A box drawn on a photo is as large as the object it marks (WCAG 2.5.8, "essential"); the
      // list beside the picture is the 24 px way to the same act.
      drawn_size: el.getAttribute('data-target-size') === 'drawn',
      width: Math.round(r.width * 10) / 10,
      height: Math.round(r.height * 10) / 10,
      enabled: !(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      clipped: clipped(el),
    };
  });
  if (lean) return { controls };
  const clippedText = [...document.querySelectorAll('body *')]
    .filter((el) => visible(el) && !visuallyHidden(el) && text(el) && !el.children.length
      && clipped(el))
    .map((el) => ({ element: describe(el), text: text(el).slice(0, 80) }));
  const root = document.documentElement;
  const wide = [...document.querySelectorAll('body *')].filter((el) => {
    const cs = getComputedStyle(el);
    return (cs.overflowX === 'auto' || cs.overflowX === 'scroll') && visible(el)
      && el.clientWidth >= window.innerWidth * 0.9 && el.scrollWidth > el.clientWidth + 1;
  }).map(describe);
  return {
    controls,
    clipped_text: clippedText,
    page_scroll_width: root.scrollWidth,
    viewport_width: window.innerWidth,
    scrolls_sideways: root.scrollWidth > window.innerWidth + 1,
    wide_containers: wide,
  };
}
"""


FOCUS_REVEAL_WAIT_MS = 600
"""How long a control hidden at rest may take to show after focus (a CSS opacity transition)."""


def inspect_page(page: Any, *, focus_reveal: bool = True, lean: bool = False) -> dict[str, Any]:
    """What the page's controls look like and sound like; no judgment.

    `focus_reveal=False` skips the keyboard-focus check of controls hidden at rest, which costs up
    to a second and a half for each kind of hidden control; only the audit of how the controls look
    needs its answer (`hover_only`), pressing them does not.

    `lean=True` returns only the controls, each with the fields pressing reads (`audit_id`,
    `element`, `role`, `name`, `scroll_region`, `pressed`, `enabled`): no sizes, no clipped text, no
    focus check. Pressing reads the page again after every screen it leaves, and the full
    measurement of a page with a thousand controls took seconds each time.
    """
    data: dict[str, Any] = page.evaluate(INSPECT_JS, lean)
    if focus_reveal and not lean:
        _clear_focus_revealed(page, data['controls'])
    return data


def _clear_focus_revealed(page: Any, controls: list[dict[str, Any]]) -> None:
    """A control hidden at rest that shows on keyboard focus is reachable without a mouse, so it
    is not hover-only. One control of each kind is focused (a grid repeats the same check on every
    tile) and the answer holds for the others of that kind."""
    revealed: dict[str, bool] = {}
    for control in controls:
        if not control['hover_only']:
            continue
        kind = control['element']
        if kind not in revealed:
            revealed[kind] = _shows_on_focus(page, control['audit_id'])
        if revealed[kind]:
            control['hover_only'] = False


def _shows_on_focus(page: Any, audit_id: int) -> bool:
    target = page.locator(f'[data-audit-id="{audit_id}"]')
    try:
        target.focus(timeout=FOCUS_REVEAL_WAIT_MS)
        page.wait_for_function(
            '(id) => document.querySelector(`[data-audit-id="${id}"]`)'
            '.checkVisibility({ opacityProperty: true })',
            arg=audit_id,
            timeout=FOCUS_REVEAL_WAIT_MS,
        )
    except PlaywrightError:
        return False
    finally:
        page.evaluate('() => document.activeElement && document.activeElement.blur()')
    return True


SCROLL_EXTRA_JS = """
() => Math.max(0, ...[...document.querySelectorAll('body *')].filter((el) => {
  const cs = getComputedStyle(el);
  return (cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.clientHeight > 200;
}).map((el) => el.scrollHeight - el.clientHeight));
"""

# Marks the scroll container with the most to scroll and returns how far it can go.
LONGEST_SCROLLER_JS = """
() => {
  document.querySelectorAll('[data-audit-scroller]').forEach((e) => e.removeAttribute('data-audit-scroller'));
  let best = null, room = 0;
  for (const el of document.querySelectorAll('body *')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.clientHeight > 200
        && el.scrollHeight - el.clientHeight > room) {
      best = el; room = el.scrollHeight - el.clientHeight;
    }
  }
  if (best) best.setAttribute('data-audit-scroller', '');
  return room;
}
"""

DIALOG_OPEN_JS = """
() => [...document.querySelectorAll('[role=dialog],[role=alertdialog],dialog[open]')]
  .some((d) => d.checkVisibility())
"""

# Lazy images load only when scrolled near, so each is made eager; the answer is how many pictures
# the page has and how many are still on their way. A decoded picture is one the shot can paint.
IMAGES_JS = """
async () => {
  const images = [...document.images];
  images.forEach((i) => { if (i.loading === 'lazy') i.loading = 'eager'; });
  const pending = images.filter((i) => !i.complete).length;
  await Promise.all(images.filter((i) => i.complete).map((i) => i.decode().catch(() => null)));
  return [images.length, pending];
}
"""
IMAGE_QUIET_MS = 200  # the picture count must hold still this long: a page adds avatars late


def settle_images(page: Any, timeout_ms: int = IMAGE_WAIT_MS) -> None:
    """Wait until every picture on the page has loaded (or failed) and no more are being added, so a
    shot never shows a thumbnail or avatar half way in. A picture that never settles is shot as it
    is after `timeout_ms`."""
    deadline = time.monotonic() + timeout_ms / 1000
    settled_at: int | None = None
    while time.monotonic() < deadline:
        count, pending = page.evaluate(IMAGES_JS)
        if pending == 0 and settled_at == count:
            return
        settled_at = count if pending == 0 else None
        page.wait_for_timeout(IMAGE_QUIET_MS)


NO_FRAME = (
    'Unable to capture screenshot'  # Chromium's answer before a new browser has drawn a frame
)
PICTURE_TRIES = 5
PICTURE_AGAIN_MS = 500


def take_picture(page: Any, **options: Any) -> None:
    """`page.screenshot`, asked again when Chromium has no frame to give yet: on a loaded host the first picture of a new
    browser was refused in 18 of 48 runs, whatever the page. Every other error is the caller's at once."""
    for left in reversed(range(PICTURE_TRIES)):
        try:
            page.screenshot(**options)
        except PlaywrightError as exc:
            if NO_FRAME not in str(exc) or not left:
                raise
            page.wait_for_timeout(PICTURE_AGAIN_MS)
        else:
            return


def capture_whole(page: Any, path: Path) -> list[Path]:
    """Picture the page with its scroll containers shown in full: the app scrolls inside its own
    box, so a plain full-page shot ends at the window. The window is made as tall as the longest
    scroller needs, then put back.

    With a dialog open the shot is the window itself (a dialog sits mid-way down a tall page). A
    scroller longer than the window also gets its top and its end at full size, since a very tall
    shot is scaled down when it is looked at; those files (`<name>-top.png`, `<name>-end.png`) are
    returned."""
    settle_images(page)
    size = page.viewport_size
    if page.evaluate(DIALOG_OPEN_JS):
        take_picture(page, path=str(path))
        return []
    extra = int(page.evaluate(SCROLL_EXTRA_JS))
    crops = _capture_ends(page, path) if extra > size['height'] else []
    if extra > 0:
        page.set_viewport_size(
            {'width': size['width'], 'height': min(size['height'] + extra, MAX_CAPTURE_PX)}
        )
    settle_images(page)
    take_picture(page, path=str(path), full_page=True)
    if extra > 0:
        page.set_viewport_size(size)
    return crops


def _capture_ends(page: Any, path: Path) -> list[Path]:
    """The window on the start and on the end of the longest scroller, then back to the start."""
    room = int(page.evaluate(LONGEST_SCROLLER_JS))
    scroller = page.locator('[data-audit-scroller]')
    top = path.with_name(f'{path.stem}-top.png')
    end = path.with_name(f'{path.stem}-end.png')
    take_picture(page, path=str(top))
    scroller.evaluate('(el, y) => { el.scrollTop = y; }', room)
    settle_images(page)
    take_picture(page, path=str(end))
    scroller.evaluate('(el) => { el.scrollTop = 0; }')
    return [top, end]


DESCRIBE_FOCUSED_JS = """
() => {
  const el = document.activeElement;
  if (!el || el === document.body || !el.matches(':focus-visible')) return null;
  const id = el.getAttribute('data-testid') || el.id || '';
  return `${el.tagName.toLowerCase()}${id ? `[${id}]` : ''}: ${(el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 40)}`;
}
"""


def capture_focus(page: Any, path: Path) -> str | None:
    """Tab to the first control that shows a keyboard focus ring and picture the window; the
    control's description, or None when no control took focus."""
    for _ in range(FOCUS_TABS):
        page.keyboard.press('Tab')
        described = page.evaluate(DESCRIBE_FOCUSED_JS)
        if described:
            take_picture(page, path=str(path))
            return described
    return None


MAIN_ACTS_JS = """
(max) => {
  const usable = (el) => {
    const r = el.getBoundingClientRect();
    // A control the keyboard cannot reach (`visibility: hidden`, or inside an `inert` branch such as
    // the tab strip a narrow screen replaces with a select) is no main act.
    return !el.disabled && r.width > 0 && r.height > 0 && !el.closest('[inert]')
      && el.checkVisibility({ visibilityProperty: true });
  };
  const nameOf = (el) => (el.innerText || el.getAttribute('aria-label') || '').trim();
  const isMain = (el) => el.classList.contains('btn-primary') || el.classList.contains('btn-danger')
    || el.getAttribute('type') === 'submit';
  const pick = (candidates) => {
    const seen = new Set();
    return candidates.filter((el) => usable(el) && !seen.has(nameOf(el)) && seen.add(nameOf(el)))
      .slice(0, max);
  };
  // The view's own main acts; a screen with none marked is shown by the first controls of its
  // content area or dialog (not the header and sidebar every screen shares).
  let acts = pick([...document.querySelectorAll('button')].filter(isMain));
  if (!acts.length) {
    acts = pick([...document.querySelectorAll('main button, main a[href], [role=dialog] button')]);
  }
  acts.forEach((el, i) => el.setAttribute('data-audit-act', String(i)));
  return acts.map((_, i) => i);
}
"""

RING_JS = """
(el) => {
  const cs = getComputedStyle(el);
  const outline = cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0;
  return el.matches(':focus-visible') && (outline || cs.boxShadow !== 'none');
}
"""
FOCUS_ACTS = 4
FOCUS_MARGIN_PX = 24


def capture_focus_acts(page: Any, folder: Path, stem: str) -> list[dict[str, Any]]:
    """The keyboard focus ring on each of the view's own main acts (primary, danger and submit
    buttons; with none, the first controls of its content or dialog; up to `FOCUS_ACTS`), as a close
    picture of each. A press of Tab first makes the page
    treat focus as the keyboard's. Each record names the control, its picture and whether a ring
    (an outline or a shadow) is drawn."""
    found = []
    page.keyboard.press('Tab')
    for index in page.evaluate(MAIN_ACTS_JS, FOCUS_ACTS):
        target = page.locator(f'[data-audit-act="{index}"]')
        target.focus()
        described = page.evaluate(DESCRIBE_FOCUSED_JS)
        box = target.bounding_box()
        picture = folder / f'{stem}-focus-{index + 1}.png'
        clip = None
        if box:
            vw, vh = page.viewport_size['width'], page.viewport_size['height']
            left, top = max(0, box['x'] - FOCUS_MARGIN_PX), max(0, box['y'] - FOCUS_MARGIN_PX)
            clip = {
                'x': left,
                'y': top,
                'width': min(vw - left, box['width'] + 2 * FOCUS_MARGIN_PX),
                'height': min(vh - top, box['height'] + 2 * FOCUS_MARGIN_PX),
            }
        take_picture(page, path=str(picture), clip=clip)
        found.append(
            {
                'control': described or 'unfocusable',
                'picture': str(picture),
                'ring': bool(target.evaluate(RING_JS)),
            }
        )
    return found


def focus_act_failures(acts: list[dict[str, Any]]) -> list[str]:
    """A main act that shows no focus ring when the keyboard reaches it fails (UX rule 7.1)."""
    return [f'{a["control"]}: focus ring not visible' for a in acts if not a['ring']]


def control_failures(data: dict[str, Any], width: int) -> list[str]:
    """The failing conditions of the audit's step A that `data` (from `inspect_page`) meets."""
    found = []
    for c in data['controls']:
        where = f'{c["role"]} {c["element"]}'
        if not c['name']:
            found.append(f'{where}: no accessible name')
        if c['icon_only'] and not c['tooltip']:
            found.append(f'{where} ({c["name"] or "unnamed"}): icon-only without a tooltip')
        small = min(c['width'], c['height']) < MIN_TARGET_PX
        if small and not c['inline_link'] and not c['visually_hidden'] and not c.get('drawn_size'):
            found.append(f'{where} ({c["name"]}): target {c["width"]}x{c["height"]} px under 24')
        if c['clipped']:
            found.append(f'{where} ({c["name"]}): text is clipped')
        if c.get('hover_only'):
            found.append(f'{where} ({c["name"]}): visible only on hover')
        smaller = min(c['width'], c['height']) < TOUCH_TARGET_PX
        if width <= TOUCH_MAX and smaller and not c.get('drawn_size'):
            if c.get('main_act'):
                found.append(
                    f'{where} ({c["name"]}): main act {c["width"]}x{c["height"]} px under '
                    f'{TOUCH_TARGET_PX} at {width} px'
                )
            elif c.get('kit_control') and not c['visually_hidden']:
                found.append(
                    f'{where} ({c["name"]}): touch target {c["width"]}x{c["height"]} px under '
                    f'{TOUCH_TARGET_PX} at {width} px'
                )
    found += [
        f'{t["element"]}: text "{t["text"]}" is wider than its box' for t in data['clipped_text']
    ]
    if data['scrolls_sideways']:
        found.append(
            f'page scrolls sideways at {width} px (scroll width {data["page_scroll_width"]})'
        )
    return found


def is_page_cancelled(failure: str | None) -> bool:
    """Whether a request failure is the browser dropping a load the page itself abandoned (a
    navigation away cancels the old page's chunk loads): Chromium's `net::ERR_ABORTED`, to which
    Playwright adds a hint such as `; maybe frame was detached?` (`Request.failure`)."""
    return (failure or '').startswith('net::ERR_ABORTED')


class PageLog:
    """Console errors and failed requests of one page; `stub_gaps` are the requests the audit's
    stub did not serve (501) or could not answer (its handler raised), kept apart because they are
    not findings about the product. Set `stub` to the page's stub to know the second kind.

    `refusals` are the statuses the view's stub answers on purpose (a served refusal the screen
    words for the person); a response with one of them is kept in `refused_requests`, not
    `failed_requests`. Any other status is still a failure.

    A press that opens another screen makes that screen's reads, which the view's stub does not
    serve, answer 501 as well. `park_gaps` moves those out of `stub_gaps` into `left_screen_gaps`:
    they say nothing about the view's own reads, which stay fail-closed in `stub_gaps`."""

    def __init__(self, page: Any, refusals: tuple[int, ...] = ()) -> None:
        self.console_errors: list[str] = []
        self.failed_requests: list[str] = []
        self.refusals = refusals
        self.refused_requests: list[str] = []
        self.stub_gaps: list[str] = []
        self.left_screen_gaps: list[str] = []
        self.blocked_writes: list[str] = []  # writes the live write guard refused (live mode)
        self.open_ms: dict[str, int] = {}  # where opening the page took its time (live mode)
        self.stub: Any = None
        page.on('console', self._console)
        page.on('pageerror', lambda e: self.console_errors.append(f'pageerror: {e}'))
        page.on('requestfailed', self._request_failed)
        page.on('response', self._response)

    def _request_failed(self, request: Any) -> None:
        if not is_page_cancelled(request.failure):
            self.failed_requests.append(f'{request.method} {request.url} failed')

    def _console(self, message: Any) -> None:
        # The browser's line for a failed load names no address; the response and
        # request-failed handlers have it, and classify it.
        if message.type == 'error' and not message.text.startswith('Failed to load resource'):
            self.console_errors.append(message.text)

    def _response(self, response: Any) -> None:
        if live_views.is_refused_write(response):  # refused on purpose by the live guard
            return
        line = f'{response.request.method} {response.url} {response.status}'
        if response.status == STUB_GAP_STATUS or self._stub_raised(response):
            self.stub_gaps.append(line)
        elif response.status in self.refusals:
            self.refused_requests.append(line)
        elif response.status >= 400:
            self.failed_requests.append(line)

    def park_gaps(self, since: int) -> list[str]:
        """Moves the stub gaps recorded from position `since` on (the reads of a screen a press
        opened) to `left_screen_gaps`; returns them."""
        parked = self.stub_gaps[since:]
        del self.stub_gaps[since:]
        self.left_screen_gaps += parked
        return parked

    def _stub_raised(self, response: Any) -> bool:
        if response.status < 500 or self.stub is None:
            return False
        prefix = f'{response.request.method} {response.url}: '
        return any(e.startswith(prefix) for e in self.stub.handler_errors)

    def failures(self) -> list[str]:
        return [f'console: {m}' for m in self.console_errors] + [
            f'request: {r}' for r in self.failed_requests
        ]


@contextlib.contextmanager
def serve_app(preset: str | None) -> Iterator[str]:
    """The URL of the built app: `preset`, `E2E_APP_URL`, or a build served by `vite preview`."""
    url = preset or os.environ.get('E2E_APP_URL')
    if url:
        yield url.rstrip('/')
        return
    server = states.load('harness.server')
    build = subprocess.run(
        ['npm', 'run', 'build'],
        cwd=server.ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f'npm run build failed:\n{build.stdout}\n{build.stderr}')
    port = server._free_port()
    proc = subprocess.Popen(
        ['npx', 'vite', 'preview', '--port', str(port), '--strictPort'],
        cwd=server.ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    base = f'http://localhost:{port}'
    try:
        server._wait_for_server(base, proc)
        yield base
    finally:
        server._stop_group(proc)


def parse_widths(text: str) -> tuple[int, ...]:
    """The screen widths of a comma-separated `--widths` value, in the order given, each once."""
    try:
        found = [int(part) for part in text.split(',') if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'widths are whole numbers of pixels: {text!r}') from exc
    if not found:
        raise argparse.ArgumentTypeError('give at least one width, such as 360,1440')
    for width in found:
        if not MIN_WIDTH_PX <= width <= MAX_WIDTH_PX:
            raise argparse.ArgumentTypeError(
                f'{width} px is not a screen width ({MIN_WIDTH_PX} to {MAX_WIDTH_PX})'
            )
    return tuple(dict.fromkeys(found))


def parse_args(description: str, argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('out', type=Path, help='output folder')
    parser.add_argument(
        '--route',
        action='append',
        help='only views whose id or path contains this text (repeat for several)',
    )
    parser.add_argument(
        '--widths',
        type=parse_widths,
        default=WIDTHS,
        help=f'screen widths in px, comma-separated (default: {",".join(map(str, WIDTHS))})',
    )
    parser.add_argument('--app-url', help='a running `vite preview` (default: build and serve)')
    parser.add_argument(
        '--live',
        action='store_true',
        help='audit a running deployment (needs --app-url or E2E_APP_URL), not the stub',
    )
    parser.add_argument(
        '--jobs', type=int, default=1, help='browsers working at once, each on its share of views'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='keep the states a run of this same build already finished in OUT (a run that was '
        'stopped), and open only the others',
    )
    return parser.parse_args(argv)


def build_of(app_url: str) -> str:
    """Which build of the app answers at `app_url` ('' when it cannot be told): the version SvelteKit
    writes beside every build (`kit.version`, `_app/version.json`), so a finished state is only
    ever reused by a run of the very same build."""
    try:
        with urllib.request.urlopen(f'{app_url}/_app/version.json', timeout=10) as answer:
            return str(json.load(answer).get('version', ''))
    except (OSError, ValueError):
        return ''


def finished_states(out: Path, name: str, build: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    """The states of an earlier run of `build` that finished (opened, so a result beyond a failure
    to open), read from `<name>.json` and the `<name>.share-*.json` it left when it was stopped."""
    if not build:
        return {}
    kept: dict[tuple[str, str, int], dict[str, Any]] = {}
    for part in [out / f'{name}.json', *sorted(out.glob(f'{name}.share-*.json'))]:
        try:
            data = json.loads(part.read_text())
        except (OSError, ValueError):
            continue
        if data.get('build') != build:
            continue
        for entry in data.get('results', []):
            if not any(f.startswith('could not open') for f in entry.get('failures', [])):
                kept[(entry['view'], entry['state'], entry['width'])] = entry
    return kept


def split_work(views: list[Any], jobs: int) -> list[list[int]]:
    """The indices of `views` shared among `jobs` workers so each has about the same number of
    states (the work of a view is its states times widths); each share is in view order."""
    shares: list[list[int]] = [[] for _ in range(max(1, jobs))]
    load = [0] * len(shares)
    for index in sorted(range(len(views)), key=lambda i: -len(views[i].states)):
        lightest = load.index(min(load))
        shares[lightest].append(index)
        load[lightest] += len(views[index].states)
    return [sorted(share) for share in shares if share]


@dataclass(frozen=True)
class Plan:
    """What a run does with each view state, the same for every worker."""

    app_url: str
    out: Path
    widths: tuple[int, ...]
    focus: bool
    fail_on_log: bool
    analyse_module: str
    analyse_name: str
    route: tuple[str, ...] | None
    live_routes: tuple[Any, ...] | None = None  # the resolved routes of a live run; None: stub
    report: str = ''  # the name of the run's JSON file: `<out>/<report>.json`
    pictures: bool = (
        True  # False: the run only reads the page; `collect_controls` takes the pictures
    )
    build: str = ''  # which build of the app the run is of (`build_of`)
    finished: Mapping[tuple[str, str, int], dict[str, Any]] = field(default_factory=dict)

    @property
    def live(self) -> bool:
        return self.live_routes is not None


def _analyse_of(plan: Plan) -> Analyse:
    return getattr(importlib.import_module(plan.analyse_module), plan.analyse_name)  # type: ignore[no-any-return]


Checkpoint = Callable[[list[list[dict[str, Any]]]], None]


def write_json_atomically(path: Path, body: dict[str, Any]) -> None:
    """`body` as `path`, replaced in one step so a run killed while writing leaves the last whole file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f'{path.name}.tmp')
    scratch.write_text(json.dumps(body, indent=2))
    scratch.replace(path)


def audit_views(
    views: list[Any], plan: Plan, analyse: Analyse, checkpoint: Checkpoint | None = None
) -> list[list[dict[str, Any]]]:
    """Open each state of `views` at each width of `plan`, picture it and run `analyse`; one list of
    results per view. `checkpoint` gets the results so far after every state, so a run that is
    killed (a timeout) has kept the states it finished."""
    per_view: list[list[dict[str, Any]]] = []
    todo = [
        (view.id, state.name, width)
        for view in views
        for state in view.states
        for width in plan.widths
    ]
    if all(key in plan.finished for key in todo):
        return [
            [plan.finished[(view.id, s.name, w)] for s in view.states for w in plan.widths]
            for view in views
        ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=['--use-gl=angle', '--use-angle=gl-egl'])
        for view in views:
            results: list[dict[str, Any]] = []
            per_view.append(results)
            for state in view.states:
                for width in plan.widths:
                    kept = plan.finished.get((view.id, state.name, width))
                    if kept is not None:
                        results.append(kept)
                        continue
                    shot = Shot(
                        width,
                        focus=plan.focus and width == plan.widths[0] and state is view.states[0],
                    )
                    results.append(
                        _audit_one(
                            browser,
                            plan.app_url,
                            view,
                            state,
                            shot,
                            plan.out,
                            analyse,
                            plan.fail_on_log,
                            live=plan.live,
                            pictures=plan.pictures,
                        )
                    )
                if checkpoint is not None:
                    checkpoint(per_view)
        browser.close()
    return per_view


def _share_path(plan: Plan, indices: list[int]) -> Path:
    return plan.out / f'{plan.report}.share-{indices[0]}.json'


def _audit_share(plan: Plan, indices: list[int]) -> list[list[dict[str, Any]]]:
    """One worker process: the views at `indices` of the selected registry. It keeps its finished
    states in `<report>.share-<first view>.json` (the run's own shape), removed when the run is whole."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    registry = live_views.views_of(list(plan.live_routes)) if plan.live else states.all_views()
    chosen = states.select(registry, list(plan.route) if plan.route else None)
    return audit_views(
        [chosen[i] for i in indices],
        plan,
        _analyse_of(plan),
        lambda per_view: write_json_atomically(
            _share_path(plan, indices),
            {'results': _flatten(per_view), 'uncovered_routes': [], 'build': plan.build},
        ),
    )


def _flatten(per_view: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [r for view_results in per_view for r in view_results]


def run_audit(
    name: str,
    analyse: Analyse,
    argv: list[str] | None = None,
    *,
    fail_on_log: bool = True,
    views: list[Any] | None = None,
    focus: bool = False,
    pictures: bool = True,
) -> int:
    """Open every selected view state at every width, picture it, run `analyse`, write `<name>.json`.

    `analyse(session)` returns a dict with a `failures` list. Returns the exit code:
    1 when any failure, an uncovered route or a state that would not open was recorded. With
    `focus`, the first state of each view also gets pictures of a control focused: the first
    keyboard stop and each main act. The file is rewritten after every state, so a run that is
    killed keeps the states it finished. With `--jobs N` (and no `views` given, so each worker can
    read the registry itself) N browsers each take their share of the views.
    """
    args = parse_args(__doc__ or name, argv)
    live_routes = _resolve_live(args) if args.live else None
    if live_routes is not None:
        views = None  # a live run audits the deployment's routes, never a registry given to it
        all_selected = live_views.views_of(list(live_routes))
        uncovered = [] if args.route else live_views.failures_of(list(live_routes))
    else:
        all_selected = views if views is not None else states.all_views()
        uncovered = [] if args.route else states.uncovered_routes(all_selected)
    selected = states.select(all_selected, args.route)
    with serve_app(args.app_url) as app_url:
        build = build_of(app_url)
        finished = finished_states(args.out, name, build) if args.resume else {}
        plan = Plan(
            app_url,
            args.out,
            args.widths,
            focus,
            fail_on_log,
            Path(sys.modules[analyse.__module__].__file__ or '').stem,
            analyse.__name__,
            tuple(args.route) if args.route else None,
            live_routes,
            name,
            pictures,
            build,
            finished,
        )
        shares = split_work(selected, args.jobs) if views is None else [list(range(len(selected)))]
        per_view = (
            audit_views(
                selected,
                plan,
                analyse,
                lambda so_far: write_json_atomically(
                    args.out / f'{name}.json',
                    {
                        'results': _flatten(so_far),
                        'uncovered_routes': uncovered,
                        'build': plan.build,
                    },
                ),
            )
            if len(shares) <= 1
            else _audit_in_workers(plan, shares)
        )
    results = _flatten(per_view)
    failures = sum(len(r['failures']) for r in results) + len(uncovered)
    gaps = len({g for r in results for g in r.get('stub_gaps', [])})
    sampled = sum(r.get('sampled', 0) for r in results)
    report: dict[str, Any] = {
        'results': results,
        'uncovered_routes': uncovered,
        'build': plan.build,
    }
    if live_routes is not None:
        report['unresolved_routes'] = [
            {'route': r.pattern, 'required': r.required, 'reason': r.reason}
            for r in live_routes
            if not r.resolved
        ]
    write_json_atomically(args.out / f'{name}.json', report)
    for part in args.out.glob(f'{name}.share-*.json'):
        part.unlink()
    sys.stdout.write(
        f'{name}: {len(results)} view states, {failures} failures, {gaps} stub gaps'
        f'{f", {sampled} controls sampled" if sampled else ""} -> {args.out}\n'
    )
    return 1 if failures else 0


def _resolve_live(args: argparse.Namespace) -> tuple[Any, ...]:
    """The routes of a live run with real ids, or an exit that says what the deployment lacks."""
    app_url = args.app_url or os.environ.get('E2E_APP_URL')
    if not app_url:
        raise SystemExit('--live audits a running deployment: give --app-url or set E2E_APP_URL')
    args.app_url = app_url
    try:
        return tuple(live_views.resolve(app_url.rstrip('/')))
    except (OSError, ValueError, KeyError, *live_views.RESOLVE_ERRORS) as exc:
        raise SystemExit(f'--live: cannot read the deployment at {app_url}: {exc}') from exc


def _audit_in_workers(plan: Plan, shares: list[list[int]]) -> list[list[dict[str, Any]]]:
    """The results of every share, put back in the view order a single run would have used."""
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=len(shares), mp_context=multiprocessing.get_context('spawn')
    ) as pool:
        done = list(pool.map(_audit_share, [plan] * len(shares), shares))
    by_index = {
        index: view_results
        for share, share_results in zip(shares, done, strict=True)
        for index, view_results in zip(share, share_results, strict=True)
    }
    return [by_index[index] for index in sorted(by_index)]


def audit_context(browser: Any, width: int) -> Any:
    """A browser context at `width`; the clipboard is allowed so that "Copy" buttons work. At phone
    or tablet width (up to `TOUCH_MAX`) it emulates touch (`hover: none`, `pointer: coarse`), so a
    control shown only on hover is shown as it is on a phone. The app is dark only, so the colour scheme is never varied. The
    owner's session is not a context option: `live_views.guard_live_page` sets its cookie."""
    return browser.new_context(
        viewport={'width': width, 'height': VIEWPORT_HEIGHT},
        permissions=['clipboard-read', 'clipboard-write'],
        color_scheme='dark',
        has_touch=width <= TOUCH_MAX,
        # Dates follow the browser's locale and zone: fixed, as the e2e suite fixes them, so a
        # view state that names a control by its date finds it on any host.
        locale='en-US',
        timezone_id='UTC',
    )


@dataclass(frozen=True)
class Shot:
    """How one view state is pictured: at `width`, and whether the focus pictures are taken as well."""

    width: int
    focus: bool = False


class Session:
    """One view state open on a page of its own; `reopen` starts it again on a fresh page."""

    def __init__(
        self, browser: Any, app_url: str, view: Any, state: Any, width: int, *, live: bool = False
    ) -> None:
        self.browser, self.app_url, self.view, self.state, self.width = (
            browser,
            app_url,
            view,
            state,
            width,
        )
        self.live = live
        self.context: Any = None
        self.page: Any = None
        self.stub: Any = None
        self.log: Any = None
        self.stub_gaps: list[str] = []  # of the pages this session has already closed
        self.left_screen_gaps: list[str] = []

    def reopen(self) -> None:
        """Open the state on a fresh page; one retry, since a busy server sometimes drops a first
        navigation and that must not cost a whole view its results."""
        if self.log is not None:
            self.stub_gaps += self.log.stub_gaps
            self.left_screen_gaps += self.log.left_screen_gaps
        for attempt in range(OPEN_ATTEMPTS):
            try:
                self._open()
                return
            except PlaywrightError:
                if attempt == OPEN_ATTEMPTS - 1:
                    raise

    def _open(self) -> None:
        # A live state is opened again on a new page of the same context, as a returning user opens
        # a tab: the browser's cache keeps the app's hashed files and thumbnails, so a reopen does
        # not fetch and compile the bundle again. Nothing else carries over: the app keeps no
        # localStorage or cookie, and sessionStorage belongs to the page. A stubbed state keeps a
        # context of its own: the harness serves every file through a route (nothing to cache) and
        # each state must start from clean storage.
        if self.live and self.context is not None:
            with contextlib.suppress(PlaywrightError):
                self.page.close()
        else:
            self.close()
            self.context = audit_context(self.browser, self.width)
        self.page = self.context.new_page()
        self.page.set_default_timeout(NAV_TIMEOUT_MS)
        self.log = PageLog(self.page, refusals=self.state.refusals)
        if self.live:
            live_views.open_live(self.page, self.app_url, self.view, self.log)
            return
        self.stub = states.open_state(self.page, self.app_url, self.view, self.state)
        self.log.stub = self.stub

    def close(self) -> None:
        if self.context is not None:
            self.context.close()
            self.context = None


Analyse = Callable[[Session], dict[str, Any]]


def _audit_one(
    browser: Any,
    app_url: str,
    view: Any,
    state: Any,
    shot: Shot,
    out: Path,
    analyse: Analyse | None,
    fail_on_log: bool,
    *,
    live: bool = False,
    pictures: bool = True,
) -> dict[str, Any]:
    width = shot.width
    entry: dict[str, Any] = {
        'view': view.id,
        'state': state.name,
        'width': width,
        'failures': [],
    }
    session = Session(browser, app_url, view, state, width, live=live)
    started = time.monotonic()
    try:
        session.reopen()
        folder = out / view.id
        folder.mkdir(parents=True, exist_ok=True)
        if pictures:
            picture = folder / f'{state.name}-{width}.png'
            crops = capture_whole(session.page, picture)
            entry['picture'] = str(picture.relative_to(out))
            entry['crops'] = [str(c.relative_to(out)) for c in crops]
        if analyse is not None:
            entry.update(analyse(session))
        if fail_on_log and not state.quiet:
            entry['failures'] += session.log.failures()
        if shot.focus:
            focus_picture = folder / f'{state.name}-{width}-focus.png'
            focused = capture_focus(session.page, focus_picture)
            entry['focus'] = (
                {'picture': str(focus_picture.relative_to(out)), 'control': focused}
                if focused
                else None
            )
            acts = capture_focus_acts(session.page, folder, f'{state.name}-{width}')
            entry['focus_acts'] = [
                {**act, 'picture': str(Path(act['picture']).relative_to(out))} for act in acts
            ]
            entry['failures'] += focus_act_failures(acts)
        entry['console_errors'] = session.log.console_errors
        entry['failed_requests'] = session.log.failed_requests
        entry['stub_gaps'] = sorted(set(session.stub_gaps + session.log.stub_gaps))
        entry['left_screen_gaps'] = sorted(
            set(session.left_screen_gaps + session.log.left_screen_gaps)
        )
    except (PlaywrightError, AssertionError) as exc:
        entry['failures'].append(f'could not open: {type(exc).__name__}: {str(exc)[:300]}')
    finally:
        session.close()
    # One line per state as it ends, so a run that is stopped or slow still shows where it is.
    sys.stderr.write(progress_line(entry, time.monotonic() - started))
    sys.stderr.flush()
    return entry


def progress_line(entry: dict[str, Any], seconds: float) -> str:
    sampled = f', {entry["sampled"]} sampled' if entry.get('sampled') else ''
    return (
        f'{entry["view"]}/{entry["state"]} at {entry["width"]} px: '
        f'{len(entry["failures"])} failures{sampled}, {seconds:.0f} s\n'
    )


def analyse_controls(session: Session) -> dict[str, Any]:
    data = inspect_page(session.page)
    return {**data, 'failures': control_failures(data, session.width)}


def main(argv: list[str] | None = None, views: list[Any] | None = None) -> int:
    return run_audit('controls', analyse_controls, argv, views=views, focus=True)


if __name__ == '__main__':
    sys.exit(main())
