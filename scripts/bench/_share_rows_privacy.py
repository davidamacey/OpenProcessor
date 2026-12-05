"""Rows ``privacy``, ``erase`` and ``details`` (lane EK15): what a share serves, after an erasure, and in each details choice.

Every share kind has the same layout under its base (``GET {base}``, ``{base}/photos?cursor=``, ``{base}/photos/{id}``
and ``/thumbnail``, ``/preview``, ``/full``, ``/download``): an album shared with a person (``{R}/albums/{share_id}``),
a link (``{V}/{link_id}``) and a partner's library (``{R}/partners/{partner_id}``), so one reader serves all three.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import (
    _share_content as content,
    _share_judge as judge,
    _share_planted as planted,
    _share_wire as w,
    _share_world as sw,
)
from scripts.bench._share_judge import RowResult


if TYPE_CHECKING:
    from scripts.bench._share_http import Answer, Caller
    from scripts.bench._share_run import Run

PICTURES: Final = ('thumbnail', 'preview', 'full', 'download')
PAGE_LIMIT: Final = 200
MAX_PAGES: Final = 50
ZIP_WAIT_S: Final = 900.0
ZIP_POLL_S: Final = 3.0
ZIP_DONE: Final = ('completed', 'completed_with_errors', 'done', 'ready')
READBACK_ENTRIES: Final = 25  # zip entries read back with ExifTool per choice
PROBE_PER_KIND: Final = 3  # photos of each never-shared kind asked for on every route
DETAIL_REQUIRED: Final = {
    'keep': frozenset({'taken', 'position'}), 'coarse': frozenset({'taken', 'position'}),
    'drop': frozenset({'taken'}), 'strip': frozenset({'width', 'height'}),
}  # fmt: skip
ZIP_READBACK_PHOTO: Final = 'geo'


@dataclass
class Reader:
    caller: Caller
    base: str
    label: str
    choice: str = 'keep'
    texts: dict[str, str] = field(default_factory=dict)

    def get(self, suffix: str = '', **params: Any) -> Answer:
        q = '&'.join(f'{k}={v}' for k, v in params.items() if v is not None)
        return self.caller.send('GET', f'{self.base}{suffix}' + (f'?{q}' if q else ''))

    def pages(
        self, suffix: str = '/photos', key: str = 'photos', **params: Any
    ) -> list[dict[str, Any]]:
        """Every row under ``key`` of a cursor list at ``{base}{suffix}``: the first request carries no cursor, each
        next one the ``next_cursor`` of the page before."""
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        for n in range(MAX_PAGES):
            a = self.get(suffix, limit=PAGE_LIMIT, cursor=cursor, **params)
            self.texts[f'{self.label}{suffix} page {n}'] = a.text
            body = a.json() or {}
            rows += body.get(key, [])
            cursor = body.get('next_cursor')
            if not cursor:
                break
        return rows

    def probe(self, image_id: str) -> dict[str, Answer]:
        out = {'detail': self.get(f'/photos/{image_id}')}
        out.update({p: self.get(f'/photos/{image_id}/{p}') for p in PICTURES})
        return out


def readers(run: Run) -> list[Reader]:
    """The share kinds of the row: an album shared with a viewer, a ``keep`` link, a ``photos`` link, the partner's view."""
    ids = run.world.ids
    return [
        Reader(run.person('viewer'), f'{w.R}/albums/{ids["main_share_id"]}', 'album'),
        Reader(run.visitor('keep'), f'{w.V}/{run.world.links["keep"]["link_id"]}', 'link'),
        Reader(
            run.visitor('photos'), f'{w.V}/{run.world.links["photos"]["link_id"]}', 'photos link'
        ),
        Reader(run.person('partner'), f'{w.R}/partners/{ids["partner_id"]}', 'partner'),
        *(
            Reader(run.visitor(c), f'{w.V}/{run.world.links[c]["link_id"]}', f'{c} link', c)
            for c in ('coarse', 'drop', 'strip')
        ),
    ]


def all_processed(run: Run) -> bool:
    """Every planted photo that is still in the library has a result for each coverage signal (videos are no photos)."""
    photos = sw.planted_photo_count(run.manifest)
    return not sw.coverage_short(run.person('owner'), run.world.lib(), photos)


def expected_ids(run: Run, kind: str, processed: bool) -> set[str]:
    """What a share kind may serve: the shared photos of its source (the unprocessed five only once processed)."""
    m = run.manifest
    by = m.by_file()
    if kind == 'album':
        files = m.album
    elif kind == 'photos link':
        files = m.link_photos
    else:
        files = [i.file for i in m.items]
    return {
        str(by[f].image_id)
        for f in files
        if by[f].image_id and by[f].shared and (processed or by[f].kind != 'unprocessed')
    }  # fmt: skip


def start_zip(visitor: Caller, link_id: str) -> tuple[Answer, str | None, bytes | None]:
    """Start a share zip and wait for it: ``(the start answer, export id, bytes)``; the id is ``None`` when the
    product started no zip (a link keeps five a day: ``429 share_zip_limit``) and the bytes are ``None`` when it
    never completed."""
    ref = visitor.send('POST', f'{w.V}/{link_id}/zip')
    export = ref.pick('export_id', 'id')
    if not export:
        return ref, None, None
    deadline = time.monotonic() + ZIP_WAIT_S
    while time.monotonic() < deadline:
        if str(visitor.send('GET', f'{w.V}/{link_id}/zip/{export}').pick('state')) in ZIP_DONE:
            return ref, str(export), visitor.send('GET', f'{w.V}/{link_id}/zip/{export}/file').body
        time.sleep(ZIP_POLL_S)
    return ref, str(export), None


def fetch_zip(visitor: Caller, link_id: str) -> tuple[str | None, bytes | None]:
    """Start a share zip, wait for it, return ``(export id, bytes)``; ``(id, None)`` when it never completed."""
    _, export, data = start_zip(visitor, link_id)
    return export, data


def zip_parts(
    data: bytes, limit: int | None = READBACK_ENTRIES
) -> tuple[list[str], str, dict[str, bytes]]:
    """Entry names, the manifest text and the bytes of the first ``limit`` picture entries (all when ``None``)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        manifest = next(
            (
                z.read(n).decode('utf-8', 'replace')
                for n in names
                if n.lower().endswith('manifest.json')
            ),
            '',
        )
        return (
            names,
            manifest,
            {n: z.read(n) for n in names[:limit] if not n.lower().endswith(('.json', '.xmp'))},
        )


def forbidden_for(run: Run, choice: str) -> dict[str, list[str]]:
    m = run.manifest
    out = {
        'excluded_image': sorted(m.forbidden_image_ids()),
        'photo_text': [i.plate for i in m.of_kind('plate') if i.plate],
    }
    if choice != 'keep':
        out['marker'] = [w.MARKER]
    return out


def privacy(run: Run) -> RowResult:
    res = RowResult('privacy')
    processed = all_processed(run)
    never = [i for i in run.manifest.items if not i.shared and i.image_id]
    probes = [
        i.image_id
        for k in sorted({i.kind for i in never})
        for i in [x for x in never if x.kind == k][:PROBE_PER_KIND]
        if i.image_id
    ]
    leaked: list[Any] = []
    problems: list[str] = []
    for r in readers(run):
        rows = r.pages()
        served = {str(p['image_id']) for p in rows}
        allowed = expected_ids(run, r.label, processed)
        extra, missing = sorted(served - allowed), sorted(allowed - served)
        leaked += [(r.label, 'served not shared', i) for i in extra]
        res.detail[f'{r.label}_missing_shared'] = len(missing)
        r.texts[f'{r.label} header'] = r.get().text
        for image in probes:
            for route, a in r.probe(image).items():
                if a.status != w.HTTP_NOT_FOUND:
                    leaked.append((r.label, f'{route} of an excluded photo', a.status))
                problems += [f'{r.label} {route}: {m}' for m in judge.server_path_problems(a.text)]
        leaked += [(*x, r.label) for x in judge.leaks(r.texts, forbidden_for(run, r.choice))]
        problems += [
            f'{r.label} {p}'
            for t in r.texts.values()
            for p in judge.never_served(json.loads(t) if t.startswith(('{', '[')) else {})
        ]
    res.add(
        'excluded_photos_served',
        '0 planted photos on any surface of any share kind',
        len(leaked),
        not leaked,
    )
    res.add(
        'error_bodies_and_text',
        'no server path in an error body, 0 text lines or box texts in any answer',
        problems[:10],
        not problems,
    )
    res.checks += zip_privacy(run)
    res.checks += confirmed_faces_check(run)
    res.detail['leaks'] = leaked[:30]
    res.detail['first_read_while_unprocessed'] = not processed
    return res


def never_shared_files(run: Run) -> dict[str, bytes]:
    """The bytes of every planted photo no share may serve, as the kit staged and uploaded them."""
    return {
        i.file: (run.work / 'main' / i.file).read_bytes()
        for i in run.manifest.items
        if not i.shared
    }


def confirmed_faces_check(run: Run) -> list[judge.Check]:
    """Every planted person_block and person_hide photo has its face confirmed to the person of the rule: a face the
    model cannot recognise is covered only because the owner said whose it is (``--prepare`` records the count)."""
    recorded = run.world.ids.get('confirmed_faces') or {}
    seen: dict[str, Any] = {}
    ok = True
    for kind in sw.PERSON_RULE_LEVELS:
        want = len([i for i in run.manifest.of_kind(kind) if i.image_id])
        got: dict[str, Any] | None = recorded.get(kind)
        seen[kind] = got or 'no record: run --prepare again'
        ok = ok and got is not None and got['photos'] == want == got['faces']
    return [
        judge.Check(
            'planted_faces_confirmed',
            'every planted person_block and person_hide photo has its face confirmed to the rule person',
            seen,
            ok,
        )
    ]


def zip_privacy(run: Run) -> list[judge.Check]:
    """A zip of each details choice holds no planted photo, no marker (unless ``keep``), neutral names and a counts-only manifest."""
    out = []
    never = never_shared_files(run)
    for choice in ('keep', 'coarse', 'drop', 'strip'):
        link = run.world.links[choice]
        _, data = fetch_zip(run.visitor(choice), link['link_id'])
        if data is None:
            out.append(judge.Check(f'zip_{choice}', 'a share zip completes', 'no zip', False))
            continue
        names, manifest, entries = zip_parts(data, limit=None)
        bad = judge.zip_problems(names, manifest, choice, forbidden_for(run, choice))
        bad += content.leaked_entries(entries, never)
        out.append(
            judge.Check(
                f'zip_{choice}',
                'names, manifest and entries hold nothing planted',
                bad[:5],
                not bad,
            )
        )
    return out


# ------------------------------------------------------------------ details


def one_photo(run: Run, kind: str = ZIP_READBACK_PHOTO) -> Any:
    return next(i for i in run.manifest.of_kind(kind) if i.image_id)


def details(run: Run) -> RowResult:
    res = RowResult('details')
    if run.stack is None:
        res.skipped = (
            'ExifTool read-back needs --compose-project (docker compose exec api exiftool)'
        )
        return res
    photo = one_photo(run)
    for choice in w.DETAILS:
        link = run.world.links[choice]
        visitor = run.visitor(choice)
        base = f'{w.V}/{link["link_id"]}/photos/{photo.image_id}'
        served = visitor.send('GET', base).json() or {}
        bad = judge.photo_fields_problems(choice, served, DETAIL_REQUIRED[choice])
        res.add(
            f'{choice}_photo_fields',
            'the photo JSON holds exactly the fields of INTERFACE section 10',
            bad,
            not bad,
        )
        down = visitor.send('GET', f'{base}/download')
        res.checks.append(download_check(run, choice, photo, down))
        _, data = fetch_zip(visitor, link['link_id'])
        res.checks += zip_readback(run, choice, data)
    res.checks += refused_choices(run)
    return res


def download_check(run: Run, choice: str, photo: Any, down: Answer) -> judge.Check:
    if down.status != w.HTTP_OK:
        return judge.Check(f'{choice}_download', 'a download answers', down.status, False)
    if choice == 'keep':
        original = (run.work / 'main' / photo.file).read_bytes()
        same = hashlib.sha256(down.body).digest() == hashlib.sha256(original).digest()
        return judge.Check('keep_download', 'keep sends the original as stored', same, same)
    assert run.stack is not None
    bad = judge.readback_problems(choice, run.stack.exiftool(down.body))
    return judge.Check(
        f'{choice}_download',
        'ExifTool read-back of the download holds no more than the choice serves',
        bad[:8],
        not bad,
    )


def zip_readback(run: Run, choice: str, data: bytes | None) -> list[judge.Check]:
    if data is None:
        return [judge.Check(f'{choice}_zip_readback', 'the share zip completes', 'no zip', False)]
    assert run.stack is not None
    _, _, entries = zip_parts(data)
    bad: list[str] = []
    for name, blob in entries.items():
        bad += [f'{name}: {p}' for p in judge.readback_problems(choice, run.stack.exiftool(blob))]
    return [
        judge.Check(
            f'{choice}_zip_readback',
            f'{len(entries)} zip entries read back by ExifTool hold no more than the choice serves',
            bad[:8],
            not bad,
        )
    ]


def refused_choices(run: Run) -> list[judge.Check]:
    """A choice the library's location policy refuses is served refused and rejected on save (422 ``share_details_refused``)."""
    owner = run.person('owner')
    served = owner.send('GET', f'{run.world.lib()}/shares/choices').json() or {}
    refused = [
        c.get('choice', c.get('id')) for c in served.get('details', []) if c.get('allowed') is False
    ]
    out = []
    for choice in refused:
        a = owner.send(
            'PUT',
            f'{run.world.lib()}/albums/{run.world.ids["main_album_id"]}/share',
            json={'details': choice},
        )
        out.append(judge.Check(f'refused_{choice}', 'a refused choice is rejected on save', (a.status, a.code), a.status == 422 and a.code == 'share_details_refused'))  # fmt: skip
    return out


# ------------------------------------------------------------------ erase


def erase(run: Run) -> RowResult:
    res = RowResult('erase')
    owner = run.person('owner')
    lib = run.world.lib()
    two = [i for i in run.manifest.of_kind('plain') if i.image_id][:2]
    ids = [i.image_id for i in two if i.image_id]
    link_id = run.world.links['keep']['link_id']
    visitor = run.visitor('keep')
    old_zip, _ = fetch_zip(visitor, link_id)
    for image in ids:
        run.person('viewer').send(
            'POST',
            f'{w.R}/albums/{run.world.ids["main_share_id"]}/activity',
            json={'body': 'ek15 before erase', 'image_id': image},
        )
    sw.act(owner, lib, 'photos/trash', ids)
    sw.empty_trash(owner, lib)
    readers_after = readers(run)
    gone = [
        (r.label, i, a.status)
        for r in readers_after
        for i in ids
        for a in r.probe(i).values()
        if a.status != w.HTTP_NOT_FOUND
    ]
    res.add(
        'erased_photos_answer_404',
        'every share answer omits the erased photos at the next request; their pictures answer 404',
        gone,
        not gone,
    )
    listed = [
        (r.label, str(p['image_id']))
        for r in readers_after
        for p in r.pages()
        if str(p['image_id']) in ids
    ]
    res.add('erased_photos_not_listed', 'no page lists an erased photo', listed, not listed)
    feed = (
        run.person('viewer')
        .send('GET', f'{w.R}/albums/{run.world.ids["main_share_id"]}/activity')
        .json()
        or {}
    )
    left = [x for x in feed.get('items', []) if x.get('image_id') in ids]
    res.add(
        'comments_and_likes_gone',
        'comments and likes of an erased photo are gone',
        len(left),
        not left,
    )
    stale = visitor.send('GET', f'{w.V}/{link_id}/zip/{old_zip}') if old_zip else None
    res.add('old_zip_refused', f'a zip made before the erasure is refused {w.ZIP_STALE_STATUS} {w.STALE_ZIP_CODE}', None if stale is None else (stale.status, stale.code), stale is not None and stale.status == w.ZIP_STALE_STATUS and stale.code == w.STALE_ZIP_CODE)  # fmt: skip
    res.checks += stale_zip_variants(run, erased=set(ids))
    return res


def _served_album_items(m: planted.Manifest, erased: set[str]) -> list[planted.Item]:
    """The photos of the shared album (the ``keep`` link's target) the link serves and the row has not erased."""
    by = m.by_file()
    return [
        by[name]
        for name in m.album
        if by[name].image_id
        and by[name].shared
        and by[name].kind != 'unprocessed'
        and by[name].image_id not in erased
    ]


def zip_probe_target(m: planted.Manifest, erased: set[str]) -> planted.Item:
    """The first photo of the shared album that the link serves and the row has not just erased; a world with
    none stops the row instead of probing nothing."""
    served = _served_album_items(m, erased)
    if not served:
        raise sw.StepError(
            'no photo the keep link serves is left in the album for the stale-zip probe'
        )
    return served[0]


def zip_rule_target(m: planted.Manifest, erased: set[str], target: planted.Item) -> planted.Item:
    """Another photo the keep link serves, for the date rule probe (the photos link's plain ones are no part of
    the album, so the album is read here too)."""
    for item in _served_album_items(m, erased):
        if item is not target:
            return item
    raise sw.StepError('no second photo the keep link serves is left for the stale-zip rule probe')


def stale_zip_variants(run: Run, erased: set[str]) -> list[judge.Check]:
    """The same 410 for a zip whose photo was hidden since, or newly covered by a rule. Each probe makes its zip
    on a link of its own (a link keeps five zips a day and the other rows use the ``keep`` link too); a probe
    whose zip was never made fails with the start answer instead of asking for an export that does not exist."""
    owner, lib = run.person('owner'), run.world.lib()
    out = []
    target = zip_probe_target(run.manifest, erased)
    made = stale_zip_made(run, 'coarse', 'zip_after_hide', f'a zip whose photo was hidden is refused {w.ZIP_STALE_STATUS}')  # fmt: skip
    if isinstance(made, judge.Check):
        out.append(made)
    else:
        visitor, link_id, export = made
        sw.act(owner, lib, 'photos/annotations', [str(target.image_id)], {'set': {'hidden': True}})
        a = visitor.send('GET', f'{w.V}/{link_id}/zip/{export}')
        sw.act(owner, lib, 'photos/annotations', [str(target.image_id)], {'set': {'hidden': False}})
        out.append(judge.Check('zip_after_hide', f'a zip whose photo was hidden is refused {w.ZIP_STALE_STATUS}', a.status, a.status == w.ZIP_STALE_STATUS))  # fmt: skip
    other = zip_rule_target(run.manifest, erased, target)
    made = stale_zip_made(run, 'drop', 'zip_after_rule', f'a zip whose photo a rule newly covers is refused {w.ZIP_STALE_STATUS}')  # fmt: skip
    if isinstance(made, judge.Check):
        out.append(made)
        return out
    visitor, link_id, export = made
    day = (other.taken or '2020:01:01')[:10].replace(':', '-')
    rule = owner.send(
        'POST',
        f'{lib}/exclusions',
        json={'subject_kind': 'date_range', 'subject': {'from': day, 'to': day}, 'level': 'block'},
    )
    a = visitor.send('GET', f'{w.V}/{link_id}/zip/{export}')
    if rule.pick('rule_id'):
        owner.send('DELETE', f'{lib}/exclusions/{rule.pick("rule_id")}')
    out.append(
        judge.Check(
            'zip_after_rule',
            f'a zip whose photo a rule newly covers is refused {w.ZIP_STALE_STATUS}',
            a.status,
            a.status == w.ZIP_STALE_STATUS,
        )
    )
    return out


def stale_zip_made(
    run: Run, choice: str, name: str, bar: str
) -> tuple[Caller, str, str] | judge.Check:
    """A finished zip of the ``choice`` link: ``(visitor, link id, export id)``, or the failed check that says
    what answered the start when none was made."""
    visitor = run.visitor(choice)
    link_id = run.world.links[choice]['link_id']
    ref, export, _ = start_zip(visitor, link_id)
    if export is None:
        return judge.Check(name, bar, {'zip_start': (ref.status, ref.code)}, False)
    return visitor, link_id, export
