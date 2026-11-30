"""Run RQ6: fusion, the independence of the queries from generated captions, the paired interval, missing
photos, the resumable caption writer and the cost arithmetic (offline, no model, no database)."""

from __future__ import annotations

import inspect
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.research.idle_captions import caption, score


# ---- reciprocal rank fusion, constant 60 ------------------------------------------------------------------------


def test_rrf_constant_60_on_two_hand_made_lists() -> None:
    a, b = [1, 2, 3], [3, 1, 4]
    # 1: 1/61 + 1/62, 3: 1/63 + 1/61, 2: 1/62, 4: 1/63
    assert score._fuse([a, b]) == [1, 3, 2, 4]


def test_fusion_ties_go_to_the_larger_key() -> None:
    # 1 and 2 each score 1/61 + 1/62: the product breaks the tie newest (largest key) first
    assert score._fuse([[1, 2], [2, 1]]) == [2, 1]


def test_rrf_matches_the_product_fusion() -> None:
    from src.services.library import search

    assert score.fuse_ranked is search.fuse_ranked  # the product's function, not a copy
    assert search.RRF_RANK_CONSTANT == 60


def test_rrf_constant_is_what_orders_a_close_pair() -> None:
    # rank 1 of one list against rank 2 of both: with constant 60 the doc in both lists is first.
    lists = [[1, 2], [3, 2]]
    assert score._fuse(lists)[0] == 2
    assert score.fuse_ranked(lists, 0)[0] != 2


def test_one_list_is_returned_as_it_is() -> None:
    assert score._fuse([[3, 1, 2]]) == [3, 1, 2]


# ---- the queries never come from a generated caption ------------------------------------------------------------

HUMAN = {
    'p1': ['A brown dog runs across the green grass.', 'Two dogs play on a lawn near trees'],
    'p2': ['A red bus stops at the old station.', 'Red double decker bus beside a station'],
    'p3': ['The sun.', 'It is.'],
}


def test_phrase_is_cut_from_the_human_caption_of_that_photo() -> None:
    qs = score.build_phrase_queries(HUMAN, ['p1', 'p2', 'p3'], seed=7)
    assert {q['image_id'] for q in qs} == {'p1', 'p2'}  # p3 has no run of 2 content words
    for q in qs:
        words = q['text'].split()
        assert 2 <= len(words) <= 4
        toks = [score.tokens(c) for c in HUMAN[q['image_id']]]
        assert any(
            toks_i[i : i + len(words)] == words for toks_i in toks for i in range(len(toks_i))
        ), q
        assert q['truth'] == [['p1', 'p2'].index(q['image_id'])]


def test_phrase_queries_do_not_read_generated_captions() -> None:
    params = inspect.signature(score.build_phrase_queries).parameters
    assert list(params) == ['human', 'order', 'seed']
    base = score.build_phrase_queries(HUMAN, ['p1', 'p2', 'p3'], seed=7)
    again = score.build_phrase_queries(dict(reversed(list(HUMAN.items()))), ['p1', 'p2', 'p3'], 7)
    assert base == again  # same seed, same photos: same phrases whatever the dict order
    other = score.build_phrase_queries(HUMAN, ['p1', 'p2', 'p3'], seed=8)
    assert [q['text'] for q in other] != [q['text'] for q in base] or len(base) < 2


def test_prepare_writes_the_same_queries_whatever_captions_exist(tmp_path: Path) -> None:
    man = tmp_path / 'm.json'
    man.write_text(
        json.dumps(
            {
                'missing': ['p9'],
                'photos': [
                    {'image_id': 'p1', 'source': 'x'},
                    {'image_id': 'p2', 'source': 'x'},
                    {'image_id': 'p9', 'source': 'missing'},
                ],
            }
        )
    )
    sents = tmp_path / 's.jsonl'
    sents.write_text(
        '{"id":"H1","text":"x","words":["bus","station"]}\n'
        '{"id":"H2","text":"y","words":[]}\n'
        '{"id":"H3","text":"z","words":["zebra"]}\n'
    )
    out1, out2 = tmp_path / 'o1', tmp_path / 'o2'
    (out2).mkdir()
    (out2 / 'captions_x.jsonl').write_text('{"key": "p1", "caption": "a spaceship"}\n')
    for out in (out1, out2):
        score.write_queries(man, HUMAN, sents, out, seed=7)
    a = json.loads((out1 / 'queries.json').read_text())
    b = json.loads((out2 / 'queries.json').read_text())
    assert a == b
    assert a['photos'] == ['p1', 'p2']
    assert a['counts']['missing_photos'] == 1
    assert a['counts']['sentences_without_words'] == 1
    assert a['counts']['sentences_not_applicable'] == 1  # "zebra" is in no human caption
    kinds = {q['kind'] for q in a['queries']}
    assert kinds == {'a', 'b'}
    qa = next(q for q in a['queries'] if q['kind'] == 'a')
    assert qa['text'] == 'bus station'
    assert qa['truth'] == [1]  # p2 holds both words in one of its captions


# ---- the paired interval ----------------------------------------------------------------------------------------


def test_bootstrap_of_two_equal_systems_is_around_zero() -> None:
    rng = np.random.default_rng(3)
    same = rng.integers(0, 2, 400).astype(float)
    g = score.paired_gain(same, same.copy(), seed=1)
    assert g['delta'] == 0.0
    assert g['lo'] <= 0.0 <= g['hi']
    # two different systems with the same hit rate: the interval still holds 0
    a = (rng.random(2000) < 0.5).astype(float)
    b = (rng.random(2000) < 0.5).astype(float)
    g2 = score.paired_gain(a, b, seed=1)
    assert g2['lo'] < 0.0 < g2['hi']


def test_bootstrap_sees_a_real_gain() -> None:
    rng = np.random.default_rng(4)
    b = (rng.random(2000) < 0.3).astype(float)
    a = np.maximum(b, (rng.random(2000) < 0.2).astype(float))
    g = score.paired_gain(a, b, seed=1)
    assert g['lo'] > 0.0
    assert g['delta'] == pytest.approx(float((a - b).mean()))


def test_bar_needs_both_the_size_and_the_interval() -> None:
    assert score.meets_bar({'delta': 0.06, 'lo': 0.01, 'hi': 0.1})
    assert not score.meets_bar({'delta': 0.06, 'lo': -0.01, 'hi': 0.1})
    assert not score.meets_bar({'delta': 0.04, 'lo': 0.01, 'hi': 0.07})


# ---- arms and recall --------------------------------------------------------------------------------------------


def test_arms_fuse_the_lists_the_registration_names() -> None:
    meaning = [[10, 11, 12]]
    words = {'base': [[11]], 'caps:s': [[12, 11]], 'doc_low:s': [[12]], 'doc_equal:s': [[11, 12]]}
    arms = score.fuse_arms(meaning, words, ['s'])
    assert arms['today'] == [score._fuse([[11], [10, 11, 12]])]
    assert arms['shape1:s'] == [score._fuse([[11], [12, 11], [10, 11, 12]])]
    assert arms['shape2_low:s'] == [score._fuse([[12], [10, 11, 12]])]
    assert arms['shape2_equal:s'] == [score._fuse([[11, 12], [10, 11, 12]])]


def test_without_a_baseline_words_list_today_is_the_meaning_list() -> None:
    arms = score.fuse_arms(
        [[3, 1, 2]], {'caps:s': [[2]], 'doc_low:s': [[2]], 'doc_equal:s': [[2]]}, ['s']
    )
    assert arms['today'] == [[3, 1, 2]]
    assert arms['shape1:s'] == [score._fuse([[2], [3, 1, 2]])]


def test_recall_counts_any_right_photo_in_the_first_k() -> None:
    ranked = [[5, 6, 7], [1, 2, 3]]
    truth = [[7, 9], [4]]
    assert score.recall_at(ranked, truth, 3).tolist() == [1.0, 0.0]
    assert score.recall_at(ranked, truth, 2).tolist() == [0.0, 0.0]


def test_meaning_lists_rank_by_cosine_and_cut_at_depth() -> None:
    photos = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    queries = np.array([[0, 1], [1, 0]], dtype=np.float32)
    assert score.meaning_lists(photos, queries, depth=2) == [[1, 2], [0, 2]]


# ---- SQL and loading --------------------------------------------------------------------------------------------


def test_search_config_is_checked_before_it_reaches_sql() -> None:
    assert 'simple' in score.rank_sql('simple', depth=100)
    with pytest.raises(ValueError, match='search config'):
        score.rank_sql("simple'; DROP TABLE x; --", depth=100)


def test_search_config_defaults_to_the_products() -> None:
    from src.db.search_config import SEARCH_CONFIG

    assert score.SEARCH_CONFIG == SEARCH_CONFIG == 'op_simple'
    first = score.schema_sql(SEARCH_CONFIG).strip().splitlines()[0]
    assert (
        first == "SELECT 'op_simple'::regconfig;"
    )  # stops at once if the product migrations are missing
    assert (
        score.build_parser()
        .parse_args(['load', '--out', 'x', '--compose-dir', 'y', '--captions', 'a=b'])
        .search_config
        == 'op_simple'
    )


def test_load_sql_builds_the_three_word_shapes() -> None:
    sql = score.words_sql('simple', ['s1'])
    assert "setweight(p.base, 'A')" in sql
    assert "setweight(COALESCE(c.tsv, ''::tsvector), 'D')" in sql
    assert "'caps:s1'" in sql
    assert "'doc_low:s1'" in sql
    assert "'doc_equal:s1'" in sql


def test_shape_two_keeps_a_photo_without_a_caption_on_its_baseline_text() -> None:
    """A failed caption is a missing caption (RQ6 note, Deviation of 29 Nov): the photo stays in the shape-2 lists
    with its baseline text alone, so the caption join is a left join and a missing vector is empty, not NULL."""
    sql = score.words_sql('simple', ['s1'])
    assert "LEFT JOIN rq6.caption c ON c.idx = p.idx AND c.source = 's1'" in sql
    assert "p.base || COALESCE(c.tsv, ''::tsvector)" in sql
    assert sql.count('LEFT JOIN') == 2  # doc_low and doc_equal; caps lists only captioned photos


# ---- captions: the writer ---------------------------------------------------------------------------------------


def test_missing_photos_are_listed_not_faked(tmp_path: Path) -> None:
    (tmp_path / 'a.jpg').write_bytes(b'x')
    man = {
        'photos': [
            {'image_id': 'a', 'source': 'open_images_mirror'},
            {'image_id': 'b', 'source': 'missing'},
            {'image_id': 'c', 'source': 'flickr_640'},
        ]
    }
    present, missing, unreadable = caption.present_photos(man, tmp_path)
    assert [p.image_id for p in present] == ['a']
    assert missing == ['b']
    assert unreadable == ['c']  # pinned present but not on disk: reported, not captioned


def test_request_body_is_a_plain_text_caption_request() -> None:
    body = caption.build_body(b'jpegbytes', 'served', 'Say it.', 64, {'enable_thinking': False})
    assert body['model'] == 'served'
    assert body['temperature'] == 0
    assert body['max_tokens'] == 64
    assert body['response_format'] == {'type': 'json_object'}
    parts = body['messages'][-1]['content']
    assert parts[0] == {'type': 'text', 'text': 'Say it.' + caption.JSON_SUFFIX}
    assert parts[1]['image_url']['url'].startswith('data:image/jpeg;base64,')
    assert body['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
    assert 'extra_body' not in caption.build_body(b'x', 'm', 'p', 8, None)


def test_clean_caption_keeps_one_line() -> None:
    assert caption.clean_caption('\n  A dog   runs.  \nSecond line.') == 'A dog runs.'
    assert caption.clean_caption('"A dog."') == 'A dog.'
    assert caption.clean_caption('   ') == ''


def test_json_suffix_names_the_key_and_the_prompt_is_unchanged() -> None:
    assert caption.JSON_SUFFIX == ' Reply with a JSON object {"caption": "..."}.'
    assert caption.PROMPT.endswith('what is happening.')


@pytest.mark.parametrize(
    'reply',
    [
        '{"other": "x"}',
        'A dog runs.',
        '',
        '{"caption": ""}',
        '{"caption": 3}',
        '["a"]',
        '{"caption": " "}',
    ],
)
def test_json_caption_rejects_unusable_replies(reply: str) -> None:
    with pytest.raises(caption.CaptionError, match='unusable reply'):
        caption.parse_json_caption(reply)


def test_json_caption_takes_the_caption_key() -> None:
    assert caption.parse_json_caption('{"caption": " A dog  runs. "}') == 'A dog runs.'


def test_json_writer_stores_the_raw_reply_and_marks_unusable_rows(tmp_path: Path) -> None:
    replies = {'p0': '{"caption": "A dog."}', 'p1': 'This is a request to describe'}

    def ask(photo: caption.Photo) -> str:
        return replies[photo.image_id]

    out = tmp_path / 'c.jsonl'
    r = caption.write_captions(
        _photos(2),
        ask,
        out,
        source='s',
        max_seconds=60,
        parse=caption.parse_json_caption,
        keep_raw=True,
    )
    assert (r.written, r.failed) == (1, 1)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows[0]['caption'] == 'A dog.'
    assert rows[0]['raw'] == replies['p0']
    assert rows[1]['error'] == 'unusable reply'
    assert rows[1]['raw'] == replies['p1']
    assert caption.load_captions(out) == {'p0': 'A dog.'}


class _Fake:
    def __init__(self, fail: set[str]) -> None:
        self.fail = fail
        self.seen: list[str] = []

    def __call__(self, photo: caption.Photo) -> str:
        self.seen.append(photo.image_id)
        if photo.image_id in self.fail:
            raise caption.CaptionError('boom')
        return f'caption of {photo.image_id}'


def _photos(n: int) -> list[caption.Photo]:
    return [caption.Photo(f'p{i}', Path(f'p{i}.jpg')) for i in range(n)]


def test_writer_resumes_and_retries_errors(tmp_path: Path) -> None:
    out = tmp_path / 'c.jsonl'
    first = _Fake({'p1'})
    r1 = caption.write_captions(_photos(3), first, out, source='s', max_seconds=60)
    assert (r1.written, r1.failed) == (2, 1)
    second = _Fake(set())
    r2 = caption.write_captions(_photos(3), second, out, source='s', max_seconds=60)
    assert second.seen == ['p1']  # only the failed one is asked again
    assert (r2.written, r2.failed) == (1, 0)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r['key'] for r in rows] == ['p0', 'p1', 'p2', 'p1']  # p1: the error, then its retry
    assert caption.load_captions(out) == {f'p{i}': f'caption of p{i}' for i in range(3)}


def test_writer_stops_at_its_time_bound(tmp_path: Path) -> None:
    fake = _Fake(set())
    r = caption.write_captions(_photos(5), fake, tmp_path / 'c.jsonl', source='s', max_seconds=0)
    assert r.written == 0
    assert r.stopped_on_time


def test_empty_reply_is_an_error_not_a_caption(tmp_path: Path) -> None:
    def blank(photo: caption.Photo) -> str:  # the writer's callable shape
        return '   '

    out = tmp_path / 'c.jsonl'
    r = caption.write_captions(_photos(2), blank, out, source='s', max_seconds=60)
    assert (r.written, r.failed) == (0, 2)
    assert caption.load_captions(out) == {}


# ---- the quiet hold ---------------------------------------------------------------------------------------------


def test_gpu_hours_per_100k_photos() -> None:
    assert caption.gpu_hours_per_100k(10.0) == pytest.approx(100_000 / 10 / 3600)
    with pytest.raises(ValueError, match='rate'):
        caption.gpu_hours_per_100k(0.0)


def test_hold_repetition_records_rate_and_load(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = itertools.count(0, 0.5)
    monkeypatch.setattr(caption.time, 'monotonic', lambda: float(next(clock)))
    monkeypatch.setattr(caption.os, 'getloadavg', lambda: (1.5, 1.0, 0.5))
    fake = _Fake(set())
    row = caption.hold_repetition(_photos(2), fake, photos_n=4, max_seconds=100.0, workers=1)
    assert row['n'] == 4
    assert row['load1_before'] == 1.5
    assert row['photos_per_s'] > 0
    assert len(fake.seen) == 4  # the list is cycled up to the photo count


def test_dry_run_bodies_need_no_model(tmp_path: Path) -> None:
    pytest.importorskip('PIL')
    from PIL import Image

    paths = []
    for i in range(2):
        p = tmp_path / f'{i}.jpg'
        Image.new('RGB', (64, 48), (i * 50, 10, 10)).save(p)
        paths.append(p)
    recs = caption.dry_run_bodies(
        [caption.Photo(f'p{i}', p) for i, p in enumerate(paths)],
        'served',
        'tag',
        'Say it.',
        64,
        None,
    )
    assert [r['key'] for r in recs] == ['p0', 'p1']
    assert all(r['body']['model'] == 'served' for r in recs)
