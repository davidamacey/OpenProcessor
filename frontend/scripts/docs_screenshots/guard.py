"""The guards of the docs screenshot capture. Requests are read-only: GET/HEAD pass, every other one
is aborted except the explicit allow-list below. A page that shows an error is refused, not saved."""

from __future__ import annotations

import re
from urllib.parse import urlsplit


# The ONLY non-GET/HEAD calls the capture lets through. Each one is
# side-effect-free (a dry run, a validation, a preview or a test that writes
# nothing); anything else is aborted. (method, path regex, why, optional
# predicate over (query string, request body text)).
READ_ONLY_CALLS: list[tuple[str, re.Pattern[str], str, object]] = [
    ('POST', re.compile(r'/train/preflight$'), 'preflight report', None),
    (
        'DELETE',
        re.compile(r'/projects/[^/]+$'),
        'project delete DRY RUN (dry_run=true, no confirm) shown in the delete dialog',
        lambda q, body: 'dry_run=true' in q and 'confirm=' not in q,
    ),
    ('POST', re.compile(r'/projects/combine/preview$'), 'combine preview report', None),
    (
        'POST',
        re.compile(r'/projects/[^/]+/reprocess$'),
        "multi-item Reprocess 'Check what would run' (body dry_run: true)",
        lambda q, body: '"dry_run":true' in body.replace(' ', ''),
    ),
    (
        'POST',
        re.compile(r'/selection/summary$'),
        'counts of the selected items, for the details panel (a read with a body)',
        None,
    ),
    ('POST', re.compile(r'/export/yolo/preview$'), 'export preview report', None),
    ('POST', re.compile(r'/prompt_packs/validate$'), 'prompt-pack validation report', None),
    (
        'POST',
        re.compile(r'/prompt_packs/test$'),
        "prompt-pack 'Test on a crop' (runs the VLM on stored crops, 'Nothing is written')",
        None,
    ),
    ('POST', re.compile(r'/region_profiles/validate$'), 'region-profile validation report', None),
    (
        'POST',
        re.compile(r'/region_profiles/test$'),
        "region-profile 'Test on a crop' (runs the detector/segmenter on stored crops, writes nothing)",
        None,
    ),
    (
        'POST',
        re.compile(r'/datasets/preview$'),
        "import wizard preview (dry run: 'writes nothing', dataset problems come back as issues)",
        None,
    ),
    ('POST', re.compile(r'/keymap/validate$'), 'keymap validation report', None),
    (
        'POST',
        re.compile(r'/ingest/policy/preview$'),
        'ingest policy cost preview (a report over stored detections)',
        None,
    ),
    (
        'POST',
        re.compile(r'/region_profiles/validate_segmenter_prompt$'),
        "'Check segmenter prompt' (text-only validation report)",
        None,
    ),
    ('POST', re.compile(r'/open_vocab/validate$'), 'open-vocabulary set validation report', None),
    (
        'POST',
        re.compile(r'/open_vocab/test$'),
        "open-vocabulary 'Test on an image' (runs SAM 3 on one stored image, writes nothing)",
        None,
    ),
    ('POST', re.compile(r'/vlm/endpoints/validate$'), 'VLM endpoint validation report', None),
    (
        'POST',
        re.compile(r'/assist/runs$'),
        'assist dialog dry run (body dry_run: true: the server plans the run and writes nothing)',
        lambda q, body: '"dry_run":true' in body.replace(' ', ''),
    ),
    (
        'POST',
        re.compile(r'/assist/runs/[^/]+/apply$'),
        "assist proposal 'Apply' count (body dry_run: true: counts the members, writes nothing)",
        lambda q, body: '"dry_run":true' in body.replace(' ', ''),
    ),
]


def _allowed(method: str, url: str, body: str) -> bool:
    if method in ('GET', 'HEAD'):
        return True
    parts = urlsplit(url)
    for m, pattern, _why, pred in READ_ONLY_CALLS:
        if method == m and pattern.search(parts.path) and (pred is None or pred(parts.query, body)):
            return True
    return False


def read_only(route, blocked: list[str]) -> None:
    """Lets a read through and aborts anything else, naming it in ``blocked``."""
    req = route.request
    if _allowed(req.method, req.url, req.post_data or ''):
        route.continue_()
    else:
        blocked.append(f'{req.method} {urlsplit(req.url).path}')
        route.abort()


# What the app renders instead of the page that was asked for: the error page (ErrorPage.svelte), the
# unknown or unselectable project, the library's own not-found page, and a page that could not load
# its document.
_ERROR_PAGE = (
    "[data-testid='app-error'], [data-testid='project-unavailable'], "
    "[data-testid$='-load-error'], h1:text-is('Page not found')"
)


class ErrorPageShownError(RuntimeError):
    """The browser shows an error page or the sign-in page where a picture was wanted."""


class BlockedRequestError(RuntimeError):
    """The page asked for a write, so it shows a failed request that no user would see."""


def refuse_error_page(page) -> None:
    if urlsplit(page.url).path.startswith('/login'):
        raise ErrorPageShownError('the app shows the sign-in page')
    shown = page.locator(_ERROR_PAGE)
    if shown.count():
        text = ' '.join(shown.first.inner_text().split())[:160]
        raise ErrorPageShownError(
            f'the app shows an error page at {urlsplit(page.url).path}: {text}'
        )
