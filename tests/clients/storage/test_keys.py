"""Storage keys: relative, slash-separated, no escape from the root."""

from __future__ import annotations

import pytest

from src.domain.storage_keys import ROOT_NAMES, ParsedKey, make_key, parse_key, python_key, rust_key


UNSAFE = 'unsafe storage|unknown storage root|max_side'


def test_round_trip() -> None:
    key = make_key('projects', 'cats', 'uploads', 'a.jpg')
    assert key == 'projects/cats/uploads/a.jpg'
    assert parse_key(key) == ParsedKey(root='projects', parts=('cats', 'uploads', 'a.jpg'))


def test_root_only_key() -> None:
    assert parse_key(make_key('models')) == ParsedKey(root='models', parts=())


@pytest.mark.parametrize('part', ['..', 'a/../b', '/abs', 'a\\b', '', '.', 'a//b'])
def test_make_key_refuses_unsafe_parts(part: str) -> None:
    with pytest.raises(ValueError, match=UNSAFE):
        make_key('projects', 'cats', part)


def test_make_key_refuses_unknown_root() -> None:
    with pytest.raises(ValueError, match=UNSAFE):
        make_key('etc', 'passwd')


@pytest.mark.parametrize(
    'key',
    ['', '/projects/a', 'projects/../x', 'projects//x', 'projects\\x', 'nope/x', 'projects/a/'],
)
def test_parse_key_refuses_unsafe_keys(key: str) -> None:
    with pytest.raises(ValueError, match=UNSAFE):
        parse_key(key)


def test_root_names_are_the_plan_roots() -> None:
    assert {
        'source',
        'projects',
        'models',
        'staging',
        'upgrade',
        'bakeoff_results',
        'store',
        'incoming',
    } == ROOT_NAMES


SHA = 'ab' + '0' * 62
ORIGINAL = f'projects/12/originals/ab/{SHA}'


def test_store_is_a_root_and_its_keys_parse() -> None:
    assert 'store' in ROOT_NAMES
    key = make_key('store', 'projects', '12', 'originals', 'ab', SHA)
    assert key == f'store/{ORIGINAL}'
    assert parse_key(key).root == 'store'


def test_rust_key_and_python_key_are_inverse_on_an_original() -> None:
    assert python_key(ORIGINAL) == f'store/{ORIGINAL}'
    assert rust_key(f'store/{ORIGINAL}') == ORIGINAL
    assert rust_key(python_key(ORIGINAL)) == ORIGINAL
    assert python_key(rust_key(f'store/{ORIGINAL}')) == f'store/{ORIGINAL}'


@pytest.mark.parametrize(
    'key', [f'landing/12/{SHA}.u1.0', 'source/source_root/a/b.jpg', 'source/project_state/x/y.jpg']
)
def test_the_other_keys_are_left_alone(key: str) -> None:
    assert rust_key(key) == key
    assert python_key(key) == key


def test_cache_is_not_a_root_and_its_keys_are_refused() -> None:
    assert 'cache' not in ROOT_NAMES
    with pytest.raises(ValueError, match='unknown storage root'):
        make_key('cache', 'vlm_batch')
    with pytest.raises(ValueError, match='unknown storage root'):
        parse_key('cache/vlm_batch/x')
