"""Book layout: framing to any aspect, templates, the page programme (chapter 12, L-LO)."""

from __future__ import annotations

import dataclasses
import random
import typing

import pytest

from src.domain import print_layout as pl
from src.domain.framing import (
    FACE_MARGIN,
    PhotoSubject,
    animal_losses,
    frame_cut,
    frame_to_aspect,
    grow_face,
    shown_share,
)
from src.domain.memory_timeline import FULL_FRAME, Rect
from src.domain.print_geometry import LADDER, Slot, load_catalogue
from src.schemas.curation import library_prints as wire


_EPS = 1e-6


def _random_subject(rng: random.Random) -> PhotoSubject:
    width = rng.choice((6000, 4000, 3000, 2000))
    height = rng.choice((4000, 6000, 3000, 2500, 2000))
    faces = []
    for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
        side = rng.uniform(0.04, 0.35)
        x0, y0 = rng.uniform(0.0, 1 - side), rng.uniform(0.0, 1 - side)
        faces.append((x0, y0, x0 + side, y0 + side))
    return PhotoSubject(width, height, faces=tuple(faces))


def _inside(inner: Rect, outer: Rect, tol: float) -> bool:
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and inner[2] <= outer[2] + tol
        and inner[3] <= outer[3] + tol
    )


def _grown_union(subject: PhotoSubject) -> Rect | None:
    if not subject.faces:
        return None
    grown = [grow_face(f) for f in subject.faces]
    return (
        min(g[0] for g in grown),
        min(g[1] for g in grown),
        max(g[2] for g in grown),
        max(g[3] for g in grown),
    )


def _can_hold(subject: PhotoSubject, aspect: float, keep: Rect) -> bool:
    """Brute force: try every origin that an inequality of the problem can make extreme."""
    face = _grown_union(subject)
    pa = subject.aspect
    cw, ch = (1.0, pa / aspect) if aspect >= pa else (aspect / pa, 1.0)
    if face is None:
        return True

    def axis(size: float, f0: float, f1: float, k0: float, k1: float) -> bool:
        room = FACE_MARGIN * size
        need0, need1 = max(f0 - room, 0.0), min(f1 + room, 1.0)
        candidates = (0.0, 1.0 - size, need0 - k0 * size, need1 - k1 * size)
        for o in candidates:
            if o < -_EPS or o + size > 1.0 + _EPS:
                continue
            if o + k0 * size <= need0 + _EPS and need1 <= o + k1 * size + _EPS:
                return True
        return False

    return axis(cw, face[0], face[2], keep[0], keep[2]) and axis(
        ch, face[1], face[3], keep[1], keep[3]
    )


def test_frame_to_aspect_has_the_crop_of_the_aspect_and_holds_every_grown_face() -> None:
    rng = random.Random(12)
    for _ in range(1000):
        subject = _random_subject(rng)
        aspect = rng.uniform(0.5, 2.0)
        crop = frame_to_aspect(subject, aspect)
        if crop is None:
            assert not _can_hold(subject, aspect, FULL_FRAME)
            continue
        w, h = crop[2] - crop[0], crop[3] - crop[1]
        assert w / h * subject.aspect == pytest.approx(aspect, rel=1e-4)
        assert _inside(crop, FULL_FRAME, _EPS)
        face = _grown_union(subject)
        if face is not None:
            assert crop[0] <= face[0] + _EPS
            assert crop[1] <= face[1] + _EPS
            assert face[2] <= crop[2] + _EPS
            assert face[3] <= crop[3] + _EPS


def test_frame_to_aspect_answers_none_exactly_when_no_origin_can_hold_the_faces() -> None:
    rng = random.Random(7)
    nones = 0
    for _ in range(1500):
        subject = _random_subject(rng)
        aspect = rng.uniform(0.5, 2.0)
        keep = (
            rng.uniform(0, 0.15),
            rng.uniform(0, 0.15),
            rng.uniform(0.85, 1),
            rng.uniform(0.85, 1),
        )
        crop = frame_to_aspect(subject, aspect, keep=keep)
        assert (crop is not None) == _can_hold(subject, aspect, keep)
        nones += crop is None
    assert nones > 50


def test_frame_to_aspect_keeps_faces_inside_the_keep_part_of_the_crop() -> None:
    rng = random.Random(3)
    checked = 0
    for _ in range(1000):
        subject = _random_subject(rng)
        aspect = rng.uniform(0.5, 2.0)
        keep = (0.04, 0.04, 0.96, 0.96)
        crop = frame_to_aspect(subject, aspect, keep=keep)
        face = _grown_union(subject)
        if crop is None or face is None:
            continue
        checked += 1
        w, h = crop[2] - crop[0], crop[3] - crop[1]
        assert crop[0] + keep[0] * w <= face[0] + _EPS
        assert face[2] <= crop[0] + keep[2] * w + _EPS
        assert crop[1] + keep[1] * h <= face[1] + _EPS
        assert face[3] <= crop[1] + keep[3] * h + _EPS
    assert checked > 100


def test_a_face_on_the_photos_edge_cannot_sit_inside_a_keep_that_is_inside_the_crop() -> None:
    subject = PhotoSubject(4000, 3000, faces=((0.0, 0.4, 0.1, 0.6),))
    assert frame_to_aspect(subject, 4 / 3) is not None
    assert frame_to_aspect(subject, 4 / 3, keep=(0.05, 0.0, 1.0, 1.0)) is None


# --- templates, the page programme and the pages of a book --------------------------------


CAT = load_catalogue()
A4 = CAT.page_size('a4_portrait')


def _photos(
    n: int, seed: int = 1, *, chapters: tuple[int, ...] = (), captions: bool = True
) -> list[pl.BookPhoto]:
    """``n`` photos of mixed shapes; ``chapters`` are the sizes of consecutive chapters."""
    rng = random.Random(seed)
    cut = {}
    first = 0
    for idx, size in enumerate(chapters):
        cut[first] = pl.Chapter(idx, f'Chapter {idx}', f'About {idx}')
        first += size
    chapter = None
    out = []
    for i in range(n):
        if i in cut:
            chapter = cut[i]
        subject = _random_subject(rng)
        out.append(
            pl.BookPhoto(
                i + 1,
                subject,
                chapter if chapters else None,
                f'Place {i}, June {i % 28 + 1}' if captions else None,
            )
        )
    return out


def _opts(**kw: typing.Any) -> pl.BookOptions:
    return pl.BookOptions(title='Summer', subtitle='By the lake', period='June 2026', **kw)


def _book(
    n: int, profile_id: str = 'prodigi_book', size_id: str = 'a4_portrait', **kw: typing.Any
) -> pl.BookLayout:
    return pl.layout_book(
        _photos(n, **kw), CAT.profile(profile_id), CAT.page_size(size_id), _opts()
    )


def test_the_templates_file_parses_and_has_every_book_page() -> None:
    templates = pl.load_templates()
    ids = {t.template_id for t in templates}
    assert {
        'book_1_full',
        'book_1_caption',
        'book_2_side',
        'book_2_stacked',
        'book_3_one_two',
    } <= ids
    assert {
        'book_3_row',
        'book_4_grid',
        'book_title',
        'book_chapter',
        'book_cover',
        'book_back',
    } <= ids
    counts = {t.n_photos for t in templates if t.kind == 'book' and t.role == 'photos'}
    assert counts == {1, 2, 3, 4}


def test_template_literals_are_the_wire_literals() -> None:
    assert set(pl.PAGE_ROLES) == set(typing.get_args(wire.PageRole))
    assert set(pl.TEXT_ROLES) == set(typing.get_args(wire.TextRole))
    assert set(pl.FONTS) == set(typing.get_args(wire.TextFont))
    assert set(pl.ALIGNS) == set(typing.get_args(wire.TextAlign))


def _raw_templates() -> dict[str, typing.Any]:
    import json
    from pathlib import Path

    return json.loads(Path('examples/print/templates.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize(
    ('edit', 'message'),
    [
        (lambda r: r.update(surprise=1), 'surprise'),
        (lambda r: r['templates'][0].update(surprise=1), 'surprise'),
        (lambda r: r['templates'][0].pop('role'), 'role'),
        (lambda r: r['templates'][0]['slots'][0].update(surprise=1), 'surprise'),
        (lambda r: r['templates'][0]['slots'][0].update(box=[0, 0, 2, 1]), 'box'),
        (lambda r: r['templates'][0]['slots'][0].update(to_trim=['middle']), 'to_trim'),
        (lambda r: r['templates'][0]['texts'][0].update(font='comic'), 'font'),
        (lambda r: r['templates'][0]['texts'][0].update(min_size_pt=99), 'min_size_pt'),
        (lambda r: r['templates'][3]['texts'][0].update(for_slot=4), 'for_slot'),
        (lambda r: r['templates'][1].update(template_id='book_cover'), 'book_cover'),
    ],
)
def test_a_templates_file_with_a_bad_key_or_value_is_refused(
    edit: typing.Callable[[dict[str, typing.Any]], object], message: str
) -> None:
    raw = _raw_templates()
    edit(raw)
    with pytest.raises(pl.PrintTemplateError, match=message):
        pl.parse_templates(raw)


def test_prodigi_book_has_cover_first_back_last_no_bleed_and_pages_in_twos() -> None:
    book = _book(60)
    pages = book.pages
    assert pages[0].role == 'cover'
    assert pages[-1].role == 'back'
    assert pages[1].role == 'title'
    assert len(pages) % 2 == 0
    assert 24 <= len(pages) <= 300
    assert {p.frame.bleed_mm for p in pages} == {0.0}
    assert [p.frame.side for p in pages[:4]] == ['single', 'right', 'left', 'right']
    assert pages[-1].frame.side == 'single'


def test_lulu_has_the_bleed_page_one_on_the_right_and_slots_grown_into_it() -> None:
    book = _book(80, 'lulu_interior')
    assert book.pages[0].role == 'title'
    assert book.pages[0].frame.side == 'right'
    assert book.pages[1].frame.side == 'left'
    assert {p.frame.bleed_mm for p in book.pages} == {3.175}
    lulu = dataclasses.replace(CAT.profile('lulu_interior'), min_pages=1)
    templates = [t for t in pl.load_templates() if t.template_id in {'book_1_full', 'book_title'}]
    plain = [pl.BookPhoto(i, PhotoSubject(4000, 3000)) for i in range(1, 9)]
    full = pl.layout_book(plain, lulu, A4, _opts(), templates=templates)
    for page in full.pages[1:]:
        x0, y0, x1, y1 = page.slots[0].box_mm
        assert (x0, y0) == pytest.approx((-3.175, -3.175), abs=0.01)
        assert x1 == pytest.approx(210.0 + 3.175, abs=0.01)
        assert y1 == pytest.approx(297.0 + 3.175, abs=0.01)


def _only(*ids: str) -> list[pl.Template]:
    return [t for t in pl.load_templates() if t.template_id in set(ids)]


def _body_keys(book: pl.BookLayout) -> list[int]:
    return [s.photo_key for p in book.pages if p.role == 'photos' for s in p.slots]


def test_the_photos_keep_their_order() -> None:
    for profile in ('office', 'lulu_interior', 'prodigi_book'):
        photos = _photos(70, seed=4, chapters=(30, 25, 15))
        book = pl.layout_book(photos, CAT.profile(profile), A4, _opts())
        assert _body_keys(book) == [p.photo_key for p in photos]


def test_every_chapter_starts_on_a_new_page_after_its_chapter_page() -> None:
    photos = _photos(70, seed=5, chapters=(30, 25, 15))
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    chapter_of = {p.photo_key: p.chapter for p in photos}
    pages = book.pages
    chapter_pages = [i for i, p in enumerate(pages) if p.role == 'chapter']
    assert len(chapter_pages) == 3
    for i in chapter_pages:
        titles = [t.text for t in pages[i].texts if t.role == 'chapter']
        assert titles
        following = pages[i + 1]
        assert following.role == 'photos'
        chapter = chapter_of[following.slots[0].photo_key]
        assert chapter is not None
        assert chapter.title == titles[0]
    for page in pages:
        assert len({chapter_of[s.photo_key] for s in page.slots}) <= 1


@pytest.mark.parametrize(
    'counts', [(20, 21, 23, 24, 40, 100), (333,), (900,)], ids=['20-100', '333', '900']
)
@pytest.mark.parametrize('profile_id', ['office', 'shop_bleed', 'prodigi_book', 'lulu_interior'])
def test_the_page_count_meets_the_range_and_step_or_is_refused_for_20_to_900_photos(
    profile_id: str, counts: tuple[int, ...]
) -> None:
    profile = CAT.profile(profile_id)
    fixed = 1 + (2 if profile.cover_pages == 'first_last' else 0)
    for n in counts:
        photos = _photos(n, seed=n)
        if fixed + n < profile.min_pages:
            with pytest.raises(pl.PrintLayoutError) as caught:
                pl.layout_book(photos, profile, A4, _opts())
            assert caught.value.code == 'print_too_few_photos'
            assert caught.value.sentence
            continue
        book = pl.layout_book(photos, profile, A4, _opts())
        assert profile.page_count_ok(len(book.pages)), (profile_id, n, len(book.pages))
        assert _body_keys(book) == [p.photo_key for p in photos]


def test_too_few_photos_is_refused_with_its_sentence() -> None:
    with pytest.raises(pl.PrintLayoutError) as caught:
        _book(20)
    assert caught.value.code == 'print_too_few_photos'
    assert '24' in caught.value.sentence
    with pytest.raises(pl.PrintLayoutError) as empty:
        pl.layout_book([], CAT.profile('office'), A4, _opts())
    assert empty.value.code == 'print_too_few_photos'


def test_too_many_photos_for_the_page_limit_is_refused() -> None:
    small = dataclasses.replace(CAT.profile('office'), max_pages=10)
    with pytest.raises(pl.PrintLayoutError) as caught:
        pl.layout_book(_photos(200), small, A4, _opts())
    assert caught.value.code == 'print_too_many_photos'


def _greedy_cost(planner: pl.BookPlanner) -> float:
    """Fill every page with as many photos as the biggest template takes, the cheapest template each."""
    total, i, prev = 0.0, 0, None
    n = len(planner.photos)
    while i < n:
        count = min(max(planner.by_count), planner.run_left[i])
        options = [
            (
                planner.page_cost(i, t)
                + (pl.REPEAT_COST if t.template_id == prev and not planner.run_start[i] else 0),
                t,
            )
            for t in planner.by_count[count]
        ]
        cost, best = min(options, key=lambda o: (o[0], o[1].template_id))
        total, prev, i = total + cost, best.template_id, i + count
    return total


def test_the_programme_is_never_worse_than_a_greedy_fill() -> None:
    for seed in range(6):
        photos = _photos(60 + seed * 7, seed=seed, chapters=(20, 25 + seed, 15 + seed * 2))
        planner = pl.BookPlanner(photos, CAT.profile('office'), A4, pl.load_templates())
        solved = planner.solve(None)
        assert solved is not None
        cost, plan = solved
        assert cost <= _greedy_cost(planner) + 1e-9
        assert [i for i, _ in plan] == sorted(i for i, _ in plan)


def _brute(planner: pl.BookPlanner, target: int | None) -> float:
    n = len(planner.photos)
    best = float('inf')

    def walk(i: int, pages: int, prev: str | None, cost: float) -> None:
        nonlocal best
        if cost >= best:
            return
        if i == n:
            if target is None or pages == target:
                best = cost
            return
        for count, templates in planner.by_count.items():
            if count > planner.run_left[i]:
                continue
            for t in templates:
                repeat = (
                    pl.REPEAT_COST if t.template_id == prev and not planner.run_start[i] else 0.0
                )
                walk(i + count, pages + 1, t.template_id, cost + planner.page_cost(i, t) + repeat)

    walk(0, 0, None, 0.0)
    return best


def test_the_programme_finds_the_cheapest_sequence_by_brute_force() -> None:
    for seed in range(4):
        photos = _photos(7, seed=seed + 40, chapters=(4, 3) if seed % 2 else ())
        planner = pl.BookPlanner(photos, CAT.profile('office'), A4, pl.load_templates())
        free = planner.solve(None)
        assert free is not None
        assert free[0] == pytest.approx(_brute(planner, None))
        for target in range(planner.min_from[0], 8):
            fixed = planner.solve(target)
            assert fixed is not None
            assert len(fixed[1]) == target
            assert fixed[0] == pytest.approx(_brute(planner, target))


def test_a_count_outside_the_step_is_met_by_the_nearest_valid_count() -> None:
    profile = dataclasses.replace(CAT.profile('office'), min_pages=30, max_pages=60, page_step=4)
    photos = _photos(40, seed=9)
    book = pl.layout_book(photos, profile, A4, _opts())
    assert len(book.pages) in range(30, 61, 4)
    assert _body_keys(book) == [p.photo_key for p in photos]


def test_every_text_lies_inside_the_safe_area() -> None:
    texts = 0
    only = _only(
        'book_1_caption', 'book_1_full', 'book_title', 'book_chapter', 'book_cover', 'book_back'
    )
    for profile_id in ('office', 'shop_bleed', 'prodigi_book', 'lulu_interior'):
        size = 'a5_portrait' if profile_id != 'office' else 'a4_portrait'
        profile = dataclasses.replace(CAT.profile(profile_id), min_pages=2, page_step=1)
        photos = _photos(30, seed=3, chapters=(10, 20))
        book = pl.layout_book(photos, profile, CAT.page_size(size), _opts(), templates=only)
        for page in book.pages:
            for t in page.texts:
                texts += 1
                assert _inside(t.box_mm, page.frame.safe_box, 0.011), (profile_id, t.text_id)
        assert any(t.role == 'caption' for p in book.pages for t in p.texts)
    assert texts > 100


def test_no_slot_puts_a_grown_face_outside_the_safe_area_or_a_slot_outside_the_bleed() -> None:
    seen_bleed_slot = False
    for profile_id in ('prodigi_book', 'lulu_interior', 'shop_bleed'):
        for seed in range(8):
            book = _book(60, profile_id, 'a4_portrait', seed=seed + 10)
            photos = {p.photo_key: p for p in _photos(60, seed=seed + 10)}
            for page in book.pages:
                sx0, sy0, sx1, sy1 = page.frame.safe_box
                bx0, by0, bx1, by1 = page.frame.bleed_box
                for slot in page.slots:
                    assert _inside(slot.box_mm, (bx0, by0, bx1, by1), 0.011)
                    seen_bleed_slot |= slot.box_mm[0] < 0 or slot.box_mm[2] > page.frame.trim_w_mm
                    placed = pl.Placed(slot.box_mm, slot.crop, slot.fit, 0.0)
                    for f in pl.faces_in_mm(photos[slot.photo_key], placed):
                        assert _inside(f, (sx0, sy0, sx1, sy1), 0.02), (profile_id, slot.slot_id)
    assert seen_bleed_slot


def test_a_filled_slots_crop_has_the_slots_aspect_within_half_a_percent() -> None:
    book = _book(70, 'lulu_interior', seed=21)
    photos = {p.photo_key: p for p in _photos(70, seed=21)}
    fills = 0
    for page in book.pages:
        for slot in page.slots:
            if slot.fit != 'fill':
                continue
            fills += 1
            s = photos[slot.photo_key].subject
            crop_aspect = (slot.crop[2] - slot.crop[0]) / (slot.crop[3] - slot.crop[1]) * s.aspect
            box_aspect = (slot.box_mm[2] - slot.box_mm[0]) / (slot.box_mm[3] - slot.box_mm[1])
            assert crop_aspect == pytest.approx(box_aspect, rel=0.005)
    assert fills > 40


def test_a_whole_photo_is_the_full_frame_in_the_safe_part_of_its_slot() -> None:
    wide_faces = PhotoSubject(4000, 3000, faces=((0.0, 0.3, 0.12, 0.5), (0.88, 0.3, 1.0, 0.5)))
    photos = [pl.BookPhoto(1, wide_faces)] * 30
    templates = [t for t in pl.load_templates() if t.template_id in {'book_1_full', 'book_title'}]
    profile = dataclasses.replace(CAT.profile('office'), bleed_mm=3.0, min_pages=1)
    book = pl.layout_book(photos, profile, A4, _opts(), templates=templates)
    whole = [s for p in book.pages for s in p.slots if s.fit == 'whole']
    assert whole
    for slot in whole:
        assert slot.crop == FULL_FRAME
    assert any(w.code == 'photo_shown_whole' for w in book.warnings)


def test_a_caption_that_would_cover_a_face_moves_to_the_other_place_or_is_dropped() -> None:
    profile = dataclasses.replace(CAT.profile('office'), min_pages=1)
    low_face = PhotoSubject(2100, 3000, faces=((0.4, 0.78, 0.55, 0.93),))
    both = PhotoSubject(2100, 3000, faces=((0.4, 0.78, 0.55, 0.93), (0.4, 0.1, 0.55, 0.25)))
    clear = PhotoSubject(2100, 3000)
    photos = [
        pl.BookPhoto(1, low_face, caption='low'),
        pl.BookPhoto(2, both, caption='both'),
        pl.BookPhoto(3, clear, caption='clear'),
    ]
    templates = _only('book_1_full', 'book_title')
    book = pl.layout_book(photos, profile, A4, _opts(), templates=templates)
    by_text = {t.text: (p, t) for p in book.pages for t in p.texts if t.role == 'caption'}
    codes = {(w.code, w.page_id) for w in book.warnings}
    page_low, text_low = by_text['low']
    assert ('caption_moved', page_low.page_id) in codes
    assert text_low.box_mm[1] < page_low.frame.safe_box[1] + 40
    page_clear, text_clear = by_text['clear']
    assert text_clear.box_mm[1] > page_clear.frame.safe_box[3] - 40
    assert 'both' not in by_text
    assert any(c == 'caption_dropped' for c, _ in codes)
    for page in book.pages:
        photo = {p.photo_key: p for p in photos}
        faces = [
            f
            for s in page.slots
            for f in pl.faces_in_mm(photo[s.photo_key], pl.Placed(s.box_mm, s.crop, s.fit, 0.0))
        ]
        for t in page.texts:
            assert not any(pl._overlaps(t.box_mm, f) for f in faces)


def test_captions_off_and_a_photo_without_words_put_no_caption_on_the_page() -> None:
    photos = _photos(30, seed=2, captions=False)
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    assert not [t for p in book.pages for t in p.texts if t.role == 'caption']
    photos = _photos(30, seed=2)
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts(captions=False))
    assert not [t for p in book.pages for t in p.texts if t.role == 'caption']


def test_a_caption_longer_than_its_box_is_shortened_with_a_warning() -> None:
    long = pl.BookPhoto(1, PhotoSubject(4000, 3000), caption='x' * 300)
    templates = _only('book_1_caption', 'book_title')
    profile = dataclasses.replace(CAT.profile('office'), min_pages=1)
    book = pl.layout_book([long], profile, A4, _opts(), templates=templates)
    caption = next(t for p in book.pages for t in p.texts if t.role == 'caption')
    assert len(caption.text) == caption.max_chars
    assert caption.text.endswith('…')
    assert any(w.code == 'text_shortened' for w in book.warnings)


def test_the_title_and_chapter_pages_carry_their_words() -> None:
    photos = _photos(40, seed=6, chapters=(20, 20))
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    title = book.pages[0]
    assert title.role == 'title'
    got = {t.role: t.text for t in title.texts}
    assert got == {'title': 'Summer', 'subtitle': 'By the lake', 'date': 'June 2026'}
    chapter = [p for p in book.pages if p.role == 'chapter'][1]
    assert {t.role: t.text for t in chapter.texts} == {'chapter': 'Chapter 1', 'caption': 'About 1'}
    cover = _book(60).pages[0]
    assert [t.text for t in cover.texts] == ['Summer']
    assert cover.slots[0].photo_key == 1


def test_a_wide_group_photo_is_not_left_whole_in_a_portrait_slot_while_a_page_can_fill_it() -> None:
    wide = PhotoSubject(
        6000, 4000, faces=((0.2, 0.45, 0.27, 0.55), (0.7, 0.4, 0.76, 0.5), (0.45, 0.5, 0.5, 0.58))
    )
    tall = PhotoSubject(4000, 6000, faces=((0.35, 0.2, 0.65, 0.4),))
    photos = [pl.BookPhoto(i + 1, wide if i % 5 == 4 else tall) for i in range(60)]
    for profile in ('office', 'prodigi_book', 'shop_bleed'):
        book = pl.layout_book(photos, CAT.profile(profile), A4, _opts())
        shown = [s for p in book.pages for s in p.slots if s.fit == 'whole']
        assert not shown, (profile, len(shown))


def test_a_line_that_repeats_the_title_is_dropped_from_the_title_and_chapter_pages() -> None:
    photos = _photos(40, seed=6, chapters=(20, 20))
    opts = pl.BookOptions(
        title='December 22, 2020', subtitle='December 22, 2020', period='December 22, 2020'
    )
    book = pl.layout_book(photos, CAT.profile('office'), A4, opts)
    assert {t.role: t.text for t in book.pages[0].texts} == {'title': 'December 22, 2020'}
    same = [dataclasses.replace(p, chapter=pl.Chapter(0, 'June', 'june')) for p in photos]
    chapter = [
        p
        for p in pl.layout_book(same, CAT.profile('office'), A4, _opts()).pages
        if p.role == 'chapter'
    ]
    assert {t.role: t.text for t in chapter[0].texts} == {'chapter': 'June'}


def test_a_chapter_named_like_the_book_has_no_divider_of_its_own() -> None:
    photos = [
        dataclasses.replace(p, chapter=pl.Chapter(0, 'April 27, 2021', None))
        for p in _photos(40, seed=6)
    ]
    opts = pl.BookOptions(title='April 27, 2021', period='April 27, 2021')
    book = pl.layout_book(photos, CAT.profile('office'), A4, opts)
    assert [p.role for p in book.pages].count('chapter') == 0
    assert [p.role for p in book.pages][:2] != ['title', 'chapter']
    assert _body_keys(book) == [p.photo_key for p in photos]
    other = pl.layout_book(
        [dataclasses.replace(p, chapter=pl.Chapter(0, 'Day one', None)) for p in photos],
        CAT.profile('office'),
        A4,
        opts,
    )
    assert [p.role for p in other.pages].count('chapter') == 1


def test_the_ladder_side_and_level_of_every_slot_follow_its_pixels_and_inches() -> None:
    book = _book(70, 'lulu_interior', seed=31)
    levels = set()
    for page in book.pages:
        for slot in page.slots:
            assert slot.ladder_px in LADDER
            levels.add(slot.ppi_level)
            assert slot.ppi_level == (
                'ok' if slot.ppi >= 299.95 else 'soft' if slot.ppi >= 149.95 else 'low'
            )
    assert 'ok' in levels

    def tiny_page(subject: PhotoSubject) -> Slot:
        book = pl.layout_book(
            [pl.BookPhoto(1, subject)] * 6,
            dataclasses.replace(CAT.profile('office'), min_pages=1),
            A4,
            _opts(),
            templates=_only('book_1_full', 'book_title'),
        )
        return book.pages[1].slots[0]

    slot = tiny_page(PhotoSubject(900, 600))
    assert slot.ppi_level == 'low'
    assert slot.ladder_px == 600  # the crop holds 600 pixels: the lowest rung serves them all
    assert slot.ppi == pytest.approx(600 / (297 / 25.4), abs=0.1)
    big = tiny_page(PhotoSubject(4000, 3000))
    assert big.ladder_px == 3000  # a crop of 3000 pixels; the slot would take 3508 at 300 ppi
    assert big.ppi_level == 'soft'
    huge = tiny_page(PhotoSubject(9000, 6000))
    assert huge.ladder_px == 3600  # 3508 pixels needed: the next rung
    assert huge.ppi_level == 'ok'


def test_nine_hundred_photos_lay_out_in_one_call_inside_the_page_limit() -> None:
    book = _book(900, 'prodigi_book', seed=77)
    assert len(book.pages) <= 300
    assert _body_keys(book) == [p.photo_key for p in _photos(900, seed=77)]


def test_fitted_is_the_largest_size_of_the_photos_shape_inside_a_box() -> None:
    assert pl.fitted(2.0, (0.0, 0.0, 100.0, 100.0)) == (100.0, 50.0)
    assert pl.fitted(0.5, (10.0, 10.0, 110.0, 60.0)) == (25.0, 50.0)
    assert pl.fitted(1.0, (0.0, 0.0, 40.0, 40.0)) == (40.0, 40.0)


def test_a_slot_that_clips_a_pet_costs_more_than_one_that_holds_it() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    wide_slot = pl.TemplateSlot((0.0, 0.0, 1.0, 0.49))
    tall_slot = pl.TemplateSlot((0.0, 0.0, 1.0, 1.0))
    cat = (0.1, 0.1, 0.9, 0.6)  # the wide slot's crop is 0.476 tall: it leaves out 5% of the box
    pet = PhotoSubject(4000, 6000, animals=(cat,))
    bare = PhotoSubject(4000, 6000)
    clipped = pl.place_photo(pl.BookPhoto(1, pet), frame, wide_slot)
    plain = pl.place_photo(pl.BookPhoto(1, bare), frame, wide_slot)
    assert clipped.fit == 'fill'
    assert clipped.waste == pytest.approx(plain.waste + pl.ANIMAL_CUT_COST)
    held = pl.place_photo(pl.BookPhoto(1, pet), frame, tall_slot)
    assert held.waste == pytest.approx(
        pl.place_photo(pl.BookPhoto(1, bare), frame, tall_slot).waste
    )


def _animal_kept(subject: PhotoSubject, placed: pl.Placed) -> bool:
    """The whole photo is shown, or the crop holds every animal box but a sliver (a tail, an ear)."""
    return placed.fit == 'whole' or all(
        lost <= pl.ANIMAL_LOST_MAX for lost in animal_losses(subject, placed.crop)
    )


def test_a_frame_filling_elephant_is_never_cropped_through_in_any_slot_of_any_template() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    trunk_and_head = (0.01, 0.03, 0.99, 0.97)  # wider than tall, the head across the frame
    elephant = PhotoSubject(6000, 4000, animals=(trunk_and_head,))
    for template in pl.load_templates():
        for slot in template.slots:
            placed = pl.place_photo(pl.BookPhoto(1, elephant), frame, slot)
            assert _animal_kept(elephant, placed), (template.template_id, slot.box, placed.crop)


def test_a_macro_cat_with_its_eyes_in_the_lower_half_is_never_cropped_through() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    cat = PhotoSubject(6000, 4000, animals=((0.05, 0.2, 0.95, 0.99),))
    for template in pl.load_templates():
        for slot in template.slots:
            placed = pl.place_photo(pl.BookPhoto(1, cat), frame, slot)
            assert _animal_kept(cat, placed), (template.template_id, slot.box, placed.crop)


def test_a_book_page_for_a_frame_filling_animal_shows_it_whole_or_holds_all_of_it() -> None:
    elephant = PhotoSubject(6000, 4000, animals=((0.01, 0.03, 0.99, 0.97),))
    photos = _plain_photos(11)
    photos.insert(4, pl.BookPhoto(99, elephant))
    book = pl.layout_book(
        photos,
        dataclasses.replace(CAT.profile('office'), min_pages=1),
        A4,
        _opts(),
        templates=_only('book_3_stack', 'book_title'),
    )  # every slot is wide and short: none holds an elephant that fills the frame
    slot = next(s for p in book.pages for s in p.slots if s.photo_key == 99)
    assert slot.fit == 'whole' or all(
        lost <= pl.ANIMAL_LOST_MAX for lost in animal_losses(elephant, slot.crop)
    )


def test_a_slot_that_would_cut_deep_into_a_pet_shows_the_photo_whole() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    wide_slot = pl.TemplateSlot((0.0, 0.0, 1.0, 0.49))
    pet = PhotoSubject(4000, 6000, animals=((0.1, 0.1, 0.9, 0.9),))
    placed = pl.place_photo(pl.BookPhoto(1, pet), frame, wide_slot)
    assert placed.fit == 'whole'
    assert placed.waste >= pl.WHOLE_PENALTY


W14_ELEPHANT = (0.0, 0.001822917, 1.0, 1.0)
"""The animal box of the w14 elephant close-up (34a65c8e page 3): the detector's box runs to the frame on
every side, and the slot's crop (y 0.0018 to 0.9433) left out a 5.7% bottom strip with a tusk tip."""


def test_a_close_up_whose_box_runs_to_the_frame_is_not_trimmed_again_in_any_slot() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    elephant = PhotoSubject(4000, 3000, animals=(W14_ELEPHANT,))
    for template in pl.load_templates():
        for slot in template.slots:
            placed = pl.place_photo(pl.BookPhoto(1, elephant), frame, slot)
            assert (
                placed.fit == 'whole'
                or max(animal_losses(elephant, placed.crop), default=0.0) <= pl.FRAME_CUT_LOST_MAX
            ), (template.template_id, slot.box, placed.crop)


def test_the_w14_elephant_page_shows_the_close_up_whole_in_a_slot_of_its_shape() -> None:
    elephant = PhotoSubject(4000, 3000, animals=(W14_ELEPHANT,))
    zebra = PhotoSubject(4000, 3000, animals=((0.3, 0.55, 0.75, 0.95),))
    book = pl.layout_book(
        [pl.BookPhoto(1, elephant), pl.BookPhoto(2, zebra)],
        dataclasses.replace(CAT.profile('office'), min_pages=1),
        A4,
        _opts(),
        templates=_only('book_2_stacked', 'book_title'),
    )
    slot = next(s for p in book.pages for s in p.slots if s.photo_key == 1)
    assert slot.fit == 'whole'
    fw, fh = pl.fitted(elephant.aspect, slot.box_mm)
    assert fw * fh / ((slot.box_mm[2] - slot.box_mm[0]) * (slot.box_mm[3] - slot.box_mm[1])) > 0.9


A5 = CAT.page_size('a5_portrait')


def _letterboxed_in_shared_page(book: pl.BookLayout, photos: list[pl.BookPhoto]) -> list[int]:
    """The keys of photos shown whole in a slot of another shape on a page that holds other photos."""
    aspect = {p.photo_key: p.subject.aspect for p in photos}
    return [
        s.photo_key
        for page in book.pages
        if page.role == 'photos' and len(page.slots) > 1
        for s in page.slots
        if pl.is_letterboxed(aspect[s.photo_key], pl.Placed(s.box_mm, s.crop, s.fit, 0.0))
    ]


def test_the_w15_elephant_is_not_letterboxed_in_a_stacked_slot_beside_a_filled_photo() -> None:
    elephant = PhotoSubject(4000, 3000, animals=(W14_ELEPHANT,))
    zebra = PhotoSubject(4000, 3000, animals=((0.3, 0.55, 0.75, 0.95),))
    photos = [pl.BookPhoto(1, elephant), pl.BookPhoto(2, zebra)]
    book = pl.layout_book(
        photos, dataclasses.replace(CAT.profile('office'), min_pages=1), A5, _opts()
    )  # no slot of the template set is within 2% of 4:3 on A5: the stacked one is 1.399
    assert _letterboxed_in_shared_page(book, photos) == []
    assert _body_keys(book) == [1, 2]


def test_a_photo_that_no_slot_shape_fits_keeps_a_shared_page_when_the_templates_offer_no_own_page() -> (
    None
):
    elephant = PhotoSubject(4000, 3000, animals=(W14_ELEPHANT,))
    zebra = PhotoSubject(4000, 3000, animals=((0.3, 0.55, 0.75, 0.95),))
    photos = [pl.BookPhoto(1, elephant), pl.BookPhoto(2, zebra)]
    book = pl.layout_book(
        photos,
        dataclasses.replace(CAT.profile('office'), min_pages=1),
        A5,
        _opts(),
        templates=_only('book_2_stacked', 'book_title'),
    )
    assert _body_keys(book) == [1, 2]
    assert _letterboxed_in_shared_page(book, photos) == [1]


def test_a_whole_photo_within_the_aspect_tolerance_is_not_letterboxed() -> None:
    near = pl.Placed((0.0, 0.0, 100.0, 75.0), FULL_FRAME, 'whole', 0.0)
    far = pl.Placed((0.0, 0.0, 100.0, 70.0), FULL_FRAME, 'whole', 0.0)
    filled = pl.Placed((0.0, 0.0, 100.0, 50.0), FULL_FRAME, 'fill', 0.0)
    assert not pl.is_letterboxed(4 / 3 * 1.015, near)
    assert pl.is_letterboxed(4 / 3, far)
    assert not pl.is_letterboxed(1.0, filled)


def test_an_animal_box_inside_the_frame_keeps_its_tenth_of_slack() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    wide_slot = pl.TemplateSlot((0.0, 0.0, 1.0, 0.49))
    inside = PhotoSubject(4000, 6000, animals=((0.1, 0.1, 0.9, 0.6),))
    assert pl.place_photo(pl.BookPhoto(1, inside), frame, wide_slot).fit == 'fill'


def _cat_page_photos() -> list[pl.BookPhoto]:
    """The w14 mc page of 82d9af74 page 5: three portrait photos and a square one of three cats."""
    portrait = PhotoSubject(3000, 4000, objects=((0.2, 0.2, 0.8, 0.8),))
    cats = ((0.05, 0.55, 0.55, 0.98), (0.35, 0.05, 0.7, 0.5), (0.6, 0.1, 0.98, 0.45))
    square = PhotoSubject(3000, 3000, animals=cats)
    return [
        pl.BookPhoto(1, portrait),
        pl.BookPhoto(2, portrait),
        pl.BookPhoto(3, square),
        pl.BookPhoto(4, portrait),
    ]


def test_a_photo_that_must_be_whole_gets_a_page_of_its_own_not_a_white_gap_in_a_grid() -> None:
    photos = _cat_page_photos()
    book = pl.layout_book(
        photos, dataclasses.replace(CAT.profile('office'), min_pages=1), A4, _opts()
    )
    slot = next(s for p in book.pages for s in p.slots if s.photo_key == 3)
    assert slot.fit == 'whole'
    assert _letterboxed_in_shared_page(book, photos) == []  # in the 2 by 2 grid it left a gap
    page = next(p for p in book.pages if any(s.photo_key == 3 for s in p.slots))
    assert len(page.slots) == 1


def test_a_photo_no_crop_holds_the_faces_of_keeps_the_full_whole_charge() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    apart = PhotoSubject(6000, 4000, faces=((0.02, 0.4, 0.1, 0.55), (0.9, 0.4, 0.98, 0.55)))
    tall_slot = pl.TemplateSlot((0.0, 0.0, 0.49, 1.0))
    placed = pl.place_photo(pl.BookPhoto(1, apart), frame, tall_slot)
    assert placed.fit == 'whole'
    assert placed.waste >= pl.WHOLE_PENALTY


def _page_keys(book: pl.BookLayout) -> list[list[int]]:
    return [[s.photo_key for s in p.slots] for p in book.pages if p.role == 'photos']


def _plain_photos(n: int, **kw: typing.Any) -> list[pl.BookPhoto]:
    face = ((0.4, 0.3, 0.5, 0.45),)
    return [pl.BookPhoto(k, PhotoSubject(6000, 4000, faces=face), **kw) for k in range(1, n + 1)]


def _share_of_page(book: pl.BookLayout, key: int) -> float:
    for page in book.pages:
        for slot in page.slots:
            if slot.photo_key == key and page.role == 'photos':
                w, h = slot.box_mm[2] - slot.box_mm[0], slot.box_mm[3] - slot.box_mm[1]
                return w * h / (page.frame.trim_w_mm * page.frame.trim_h_mm)
    raise AssertionError(key)


def test_a_grainy_photo_gets_a_small_slot_and_a_sharp_one_a_big_slot() -> None:
    profile = CAT.profile('office')
    sharp = _plain_photos(24, sharpness=0.9)
    mixed = [dataclasses.replace(p, sharpness=0.0) if p.photo_key % 4 == 0 else p for p in sharp]
    base = pl.layout_book(sharp, profile, A4, _opts())
    book = pl.layout_book(mixed, profile, A4, _opts())
    grainy = [p.photo_key for p in mixed if p.sharpness == 0.0]
    assert sum(_share_of_page(book, k) for k in grainy) < sum(
        _share_of_page(base, k) for k in grainy
    )
    assert all(_share_of_page(book, k) <= 0.5 for k in grainy)


def _share_with(photo_at: int, change: typing.Callable[[pl.BookPhoto], pl.BookPhoto]) -> float:
    """The page share the photo at index ``photo_at`` of 12 plain photos gets once ``change`` is applied."""
    photos = _plain_photos(12)
    photos[photo_at] = change(photos[photo_at])
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    return _share_of_page(book, photos[photo_at].photo_key)


def test_a_photo_with_a_stored_sharpness_of_three_tenths_does_not_get_a_big_slot() -> None:
    for at in (2, 5, 8):
        assert _share_with(at, lambda p: p) > 0.4  # a sharp photo gets a half page
        assert _share_with(at, lambda p: dataclasses.replace(p, sharpness=0.3)) < 0.3


def test_a_photo_whose_face_is_cut_by_its_own_frame_goes_small_beside_clean_photos() -> None:
    def cut_face(photo: pl.BookPhoto) -> pl.BookPhoto:
        subject = dataclasses.replace(photo.subject, faces=((0.0, 0.3, 0.1, 0.45),))
        return dataclasses.replace(photo, subject=subject)

    for at in (2, 5, 8):
        assert _share_with(at, cut_face) < 0.3


def test_a_photo_too_small_for_a_big_slot_is_given_a_smaller_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = CAT.profile('office')
    face = ((0.4, 0.3, 0.5, 0.45),)
    small = PhotoSubject(1000, 667, faces=face)
    big = PhotoSubject(6000, 4000, faces=face)
    photos = [pl.BookPhoto(k, small if k % 3 == 0 else big) for k in range(1, 31)]

    def mean_ppi_of_small() -> float:
        book = pl.layout_book(photos, profile, A4, _opts())
        ppis = [
            s.ppi for p in book.pages if p.role == 'photos' for s in p.slots if s.photo_key % 3 == 0
        ]
        return sum(ppis) / len(ppis)

    with_cost = mean_ppi_of_small()
    monkeypatch.setattr(pl, 'RESOLUTION_COST', 0.0)
    assert with_cost > mean_ppi_of_small() + 5


def test_a_photo_never_measured_costs_nothing_extra() -> None:
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    slot = pl.TemplateSlot((0.0, 0.0, 1.0, 1.0))
    photo = pl.BookPhoto(1, PhotoSubject(6000, 4000))
    placed = pl.place_photo(photo, frame, slot)
    assert pl.quality_cost(photo, placed, frame) == 0.0
    soft = dataclasses.replace(photo, sharpness=0.0)
    assert pl.quality_cost(soft, placed, frame) > 0.0


def _chapter_page_words(book: pl.BookLayout) -> list[dict[str, str]]:
    return [{t.role: t.text for t in p.texts} for p in book.pages if p.role == 'chapter']


def test_a_chapter_page_with_only_a_date_says_how_many_photos_and_where() -> None:
    day = pl.Chapter(0, 'June 14, 2019', None)
    places = ['Lisbon'] * 6 + ['Sintra'] * 3 + [None] * 3 + ['Cascais'] * 2
    photos = [
        dataclasses.replace(p, chapter=day, place=places[i % len(places)])
        for i, p in enumerate(_plain_photos(28))
    ]
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    assert _chapter_page_words(book) == [
        {'chapter': 'June 14, 2019', 'caption': '28 photos in Lisbon, Sintra and Cascais'}
    ]


def test_a_chapter_page_without_any_place_still_says_how_many_photos() -> None:
    day = pl.Chapter(0, 'June 14, 2019', None)
    photos = [dataclasses.replace(p, chapter=day) for p in _plain_photos(28)]
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    assert _chapter_page_words(book)[0]['caption'] == '28 photos'


def test_a_chapter_with_words_of_its_own_keeps_them() -> None:
    chapter = pl.Chapter(0, 'June 14, 2019', 'The long way round')
    photos = [dataclasses.replace(p, chapter=chapter) for p in _plain_photos(28)]
    book = pl.layout_book(photos, CAT.profile('office'), A4, _opts())
    assert _chapter_page_words(book)[0]['caption'] == 'The long way round'


def test_a_slot_crop_leaves_out_a_background_face_the_photos_frame_cuts_and_is_not_charged_for_it() -> (
    None
):
    frame = pl.page_frame(CAT.profile('office'), A4, 'right')
    slot = pl.TemplateSlot((0.0, 0.0, 1.0, 0.49))
    main, edge = (0.4, 0.3, 0.55, 0.6), (0.0, 0.5, 0.05, 0.65)
    photo = pl.BookPhoto(1, PhotoSubject(6000, 4000, faces=(main, edge)))
    placed = pl.place_photo(photo, frame, slot)
    assert placed.fit == 'fill'
    assert shown_share(edge, placed.crop) == 0.0
    assert shown_share(grow_face(main), placed.crop) == pytest.approx(1.0)
    assert not frame_cut(photo.subject, placed.crop)
    shown = dataclasses.replace(placed, crop=FULL_FRAME)
    assert pl.quality_cost(photo, shown, frame) > pl.quality_cost(photo, placed, frame)


def _unused_band(book: pl.BookLayout) -> list[float]:
    """Per body page, the share of the live area left empty by a band the page's slots do not reach."""
    by_id = {t.template_id: t for t in pl.load_templates()}
    out = []
    for page in book.pages:
        if page.role != 'photos' or len(page.slots) < 2:
            continue
        boxes = [s.box for s in by_id[page.template_id].slots]
        reach = (max(b[2] for b in boxes) - min(b[0] for b in boxes)) * (
            max(b[3] for b in boxes) - min(b[1] for b in boxes)
        )
        out.append(1.0 - reach)
    return out


def test_a_template_with_a_band_no_slot_reaches_has_that_band_as_its_unused_share() -> None:
    by_id = {t.template_id: t for t in pl.load_templates()}
    assert by_id['book_3_row'].unused_share == pytest.approx(0.4)
    assert by_id['book_3_stack'].unused_share == 0.0
    assert by_id['book_4_grid'].unused_share == 0.0
    assert by_id['book_1_caption'].unused_share == 0.0


def test_three_tall_photos_are_not_placed_in_a_one_row_band_that_leaves_the_page_empty_above_and_below() -> (
    None
):
    tall = PhotoSubject(4000, 6000, faces=((0.4, 0.2, 0.6, 0.35),))
    photos = [pl.BookPhoto(k, tall) for k in range(1, 13)]
    square = CAT.page_size('square_8_5in')
    book = pl.layout_book(photos, CAT.profile('office'), square, _opts())
    assert max(_unused_band(book), default=0.0) < 0.1
