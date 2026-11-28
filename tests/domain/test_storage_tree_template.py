"""The readable tree's layout: tokens, undated photos, collisions, and what a template may not hold."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain import storage_tree as tree
from src.domain.storage_tree import TemplateError, TreeFacts, TreeTemplate
from src.services.library.settings import TREE_TOKENS


DEFAULT = '{yyyy}/{yyyy}-{MM}-{dd}/{filename}'
WHEN = dt.datetime(2024, 3, 9, 14, 5, 1, tzinfo=dt.UTC).replace(tzinfo=None)
"""``photo_state.taken_local`` is a naive local time."""


def _facts(key: int = 1, name: str = 'IMG_0001.JPG', **over: object) -> TreeFacts:
    base: dict[str, object] = {
        'photo_key': key,
        'name': name,
        'taken_local': WHEN,
        'camera': 'Canon EOS R5',
        'album': 'Trip: Lisbon',
    }
    base.update(over)
    return TreeFacts(**base)  # type: ignore[arg-type]


def test_the_token_list_is_the_one_the_library_setting_checks() -> None:
    assert tree.TOKENS == TREE_TOKENS


def test_every_token_has_its_value() -> None:
    layout = '{yyyy}/{MM}/{dd}/{camera}/{album}/{filename}'
    assert TreeTemplate(layout).render(_facts()) == (
        '2024/03/09/Canon EOS R5/Trip_ Lisbon/IMG_0001.JPG'
    )


def test_a_missing_camera_and_album_have_a_served_folder_name() -> None:
    path = TreeTemplate('{camera}/{album}/{filename}').render(_facts(camera=None, album=None))
    assert path == f'{tree.NO_CAMERA}/{tree.NO_ALBUM}/IMG_0001.JPG'


def test_a_photo_with_no_date_goes_to_undated_when_the_layout_uses_a_date() -> None:
    template = TreeTemplate(DEFAULT)
    assert template.render(_facts(taken_local=None)) == 'undated/IMG_0001.JPG'
    assert TreeTemplate('{camera}/{filename}').render(_facts(taken_local=None)) == (
        'Canon EOS R5/IMG_0001.JPG'
    )


@pytest.mark.parametrize(
    'template',
    [
        '',
        '../{filename}',
        '{yyyy}/../{filename}',
        '/{filename}',
        '\\{filename}',
        '{yyyy}\\{filename}',
        '{year}/{filename}',
        '{yyyy}/{filename',
        '{yyyy}//{filename}',
        '{filename}/',
        '{yyyy}/{MM}',
        'a?b/{filename}',
        'x' * 201,
    ],
)
def test_a_layout_outside_the_closed_rules_is_refused(template: str) -> None:
    with pytest.raises(TemplateError):
        TreeTemplate(template)


@pytest.mark.parametrize(
    ('name', 'clean'),
    [
        ('../../etc/passwd', 'passwd'),
        ('C:\\Users\\me\\a.jpg', 'a.jpg'),
        ('.hidden.jpg', '_hidden.jpg'),
        ('..', 'photo'),
        ('a:b|c.jpg', 'a_b_c.jpg'),
        ('trailing. ', 'trailing'),
    ],
)
def test_a_file_name_cannot_leave_the_tree_or_start_with_a_dot(name: str, clean: str) -> None:
    path = TreeTemplate('{filename}').render(_facts(name=name))
    assert path == clean
    assert '..' not in path
    assert not path.startswith(('/', '.'))


def test_a_long_name_is_cut_in_bytes_and_keeps_its_extension() -> None:
    path = TreeTemplate('{filename}').render(_facts(name='é' * 300 + '.jpg'))
    assert path.endswith('.jpg')
    assert len(path.encode()) <= tree.SEGMENT_MAX_BYTES


def test_the_revision_follows_the_layout() -> None:
    assert TreeTemplate(DEFAULT).rev == TreeTemplate(DEFAULT).rev
    assert TreeTemplate(DEFAULT).rev != TreeTemplate('{yyyy}/{filename}').rev
    assert 0 <= TreeTemplate(DEFAULT).rev < 2**31


def test_a_suffix_goes_before_the_extension() -> None:
    assert tree.with_suffix('2024/a.jpg', 1) == '2024/a.jpg'
    assert tree.with_suffix('2024/a.jpg', 2) == '2024/a (2).jpg'
    assert tree.with_suffix('a', 3) == 'a (3)'
    assert tree.with_suffix('a.tar.gz', 2) == 'a.tar (2).gz'


def _settled(ordered: list[tuple[int, str]], holders: dict[str, int]) -> dict[int, str]:
    """What the caller does: look up what is asked, ask again, until every photo has a path."""
    probed: frozenset[str] = frozenset()
    while True:
        answer = tree.assign(ordered, holders, probed)
        if not answer.need:
            return dict(answer.paths)
        probed |= answer.need


def test_two_photos_of_one_path_get_suffixes_by_photo_key() -> None:
    ordered = [(3, 'd/a.jpg'), (5, 'd/a.jpg'), (9, 'd/a.jpg'), (11, 'd/b.jpg')]
    assert _settled(ordered, {}) == {
        3: 'd/a.jpg',
        5: 'd/a (2).jpg',
        9: 'd/a (3).jpg',
        11: 'd/b.jpg',
    }


def test_the_result_does_not_depend_on_how_the_photos_are_paged() -> None:
    all_at_once = _settled([(1, 'x.jpg'), (2, 'x.jpg'), (3, 'x.jpg')], {})
    holders: dict[str, int] = {}
    paged: dict[int, str] = {}
    for page in ([(1, 'x.jpg')], [(2, 'x.jpg'), (3, 'x.jpg')]):
        got = _settled(page, holders)
        paged |= got
        holders |= {path: key for key, path in got.items()}
    assert paged == all_at_once


def test_a_path_another_photo_holds_is_not_taken_and_ones_own_is_kept() -> None:
    holders = {'x.jpg': 7, 'x (2).jpg': 8}
    assert _settled([(9, 'x.jpg')], holders) == {9: 'x (3).jpg'}
    assert _settled([(7, 'x.jpg')], holders) == {7: 'x.jpg'}


def test_an_unprobed_path_is_asked_for_and_nothing_is_guessed() -> None:
    answer = tree.assign([(1, 'a.jpg')], {}, frozenset())
    assert answer.paths == {}
    assert answer.need == {'a.jpg', 'a (2).jpg'}, (
        'the path, and one more than the photos that share it'
    )


def test_a_name_shared_by_hundreds_of_photos_is_settled_in_a_few_lookups() -> None:
    ordered = [(key, 'undated/image.jpg') for key in range(1, 501)]
    probed: frozenset[str] = frozenset()
    rounds = 0
    while True:
        rounds += 1
        answer = tree.assign(ordered, {}, probed)
        if not answer.need:
            break
        probed |= answer.need
    assert rounds <= 3
    assert len(set(answer.paths.values())) == 500
    assert answer.paths[1] == 'undated/image.jpg'
    assert answer.paths[500] == 'undated/image (500).jpg'
