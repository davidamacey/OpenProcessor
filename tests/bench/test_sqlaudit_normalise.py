"""The audit's one normaliser: placeholders, literals, lists and comments fold to one key."""

from __future__ import annotations

from scripts.bench.sqlaudit import normalise as nm


def test_every_placeholder_style_gives_the_same_text() -> None:
    texts = [
        'SELECT a FROM t WHERE x = $1 AND y = $2',
        'SELECT a FROM t WHERE x = %(x)s AND y = %(y)s',
        'SELECT a FROM t WHERE x = :x AND y = :y',
        'SELECT a FROM t WHERE x = %s AND y = %s',
        "SELECT a FROM t WHERE x = 7 AND y = 'abc'",
    ]
    assert len({nm.normalise(t) for t in texts}) == 1
    assert len({nm.key(t) for t in texts}) == 1


def test_a_cast_is_not_a_placeholder() -> None:
    assert (
        nm.normalise('SELECT x::int FROM t WHERE y = :y::text')
        == 'SELECT x::int FROM t WHERE y = ?::text'
    )


def test_lists_fold_to_one_placeholder_and_the_pg18_collapsed_form_matches() -> None:
    captured = 'SELECT 1 FROM t WHERE id IN (%s, %s, %s)'
    pgss = 'SELECT $1 FROM t WHERE id IN ($2, $3, ...)'
    assert nm.normalise(captured) == nm.normalise(pgss)
    assert nm.normalise('x IN (1, 2)') == nm.normalise('x IN (9)')


def test_comments_and_whitespace_are_dropped_but_not_inside_literals() -> None:
    a = 'SELECT /* hint */ a\n  FROM t -- trailing\n WHERE n = 1;'
    assert nm.normalise(a) == 'SELECT a FROM t WHERE n = ?'
    assert nm.normalise("SELECT '-- not a comment', ':x' FROM t") == 'SELECT ? FROM t'


def test_numbers_inside_identifiers_survive() -> None:
    assert nm.normalise('SELECT t1.c2 FROM t1 WHERE a = 10.5') == 'SELECT t1.c2 FROM t1 WHERE a = ?'


def test_a_pg_stat_statements_text_and_a_captured_text_give_one_key() -> None:
    captured = "SELECT p.photo_key FROM photo p WHERE p.project_id = %(project_id)s AND p.kind = 'image' LIMIT 50"
    pgss = 'SELECT p.photo_key FROM photo p WHERE p.project_id = $1 AND p.kind = $2 LIMIT $3'
    assert nm.key(captured) == nm.key(pgss)


def test_a_different_statement_gets_a_different_key() -> None:
    assert nm.key('SELECT a FROM t') != nm.key('SELECT b FROM t')


def test_a_template_matches_only_what_it_can_produce() -> None:
    template = f'SELECT a FROM t WHERE {nm.HOLE} ORDER BY a LIMIT :n'
    pattern = nm.template_pattern(template)
    assert nm.is_template(nm.normalise(template))
    assert pattern.fullmatch(
        nm.normalise('SELECT a FROM t WHERE x = :x AND y = :y ORDER BY a LIMIT 5')
    )
    assert not pattern.fullmatch(nm.normalise('SELECT b FROM t WHERE x = 1 ORDER BY a LIMIT 5'))
