"""Run R3: the fusion rule, the metric, the seeded queries and the SQL builders (offline)."""

from __future__ import annotations

import json
import zipfile
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.research.hybrid_search import load_postgres as db, queries as qs, score


if TYPE_CHECKING:
    from pathlib import Path


def test_rrf_two_lists_worked_by_hand() -> None:
    # k=60. List A = [10, 20, 30], list B = [20, 40, 10].
    # 10: 1/61 + 1/63 = 0.016393 + 0.015873 = 0.032266
    # 20: 1/62 + 1/61 = 0.016129 + 0.016393 = 0.032522
    # 30: 1/63 = 0.015873; 40: 1/62 = 0.016129
    assert score.rrf_fuse([[10, 20, 30], [20, 40, 10]], k=60) == [20, 10, 40, 30]


def test_rrf_default_constant_is_sixty() -> None:
    assert score.RRF_K == 60
    one = score.rrf_fuse([[1, 2]])
    assert one == [1, 2]


def test_rrf_tie_breaks_by_id() -> None:
    assert score.rrf_fuse([[5], [3]]) == [3, 5]


def test_no_text_hit_answers_the_vector_list_unchanged() -> None:
    vec = [7, 3, 9, 1]
    assert score.fused_answer([], vec) == vec
    assert score.fused_answer([], vec) is not vec


def test_text_hit_changes_the_order() -> None:
    assert score.fused_answer([9], [7, 9]) == [9, 7]


def test_recall_on_a_hand_made_ranking() -> None:
    ranked = [[1, 2, 3], [9, 8, 2], [5, 6, 7], [4] * 1]
    truth = [1, 2, 0, 4]
    r = {k: score.hits_at(ranked, truth, k).mean() for k in score.KS}
    assert r == {1: 0.5, 5: 0.75, 10: 0.75}
    assert score.hits_at(ranked, truth, 1).tolist() == [1.0, 0.0, 0.0, 1.0]


def test_unknown_word_check_requires_identity_with_the_vector_list() -> None:
    vec = [[1, 2], [3, 4]]
    assert score.unknown_word_check(vec, [[], []])['passes'] is True
    bad = score.unknown_word_check(vec, [[], [4]])
    assert bad['passes'] is False
    assert bad['with_text_hit'] == 1
    assert score.unknown_word_check([[]], [[]])['passes'] is False


def test_evaluate_reports_the_bar_and_intervals() -> None:
    truth = [1, 2, 3, 4]
    vector = [[1], [9], [3], [9]]
    text = [[], [2], [], []]
    rep = score.evaluate(truth, vector, text, text)
    assert rep['vector']['recall@10']['hits'] == 2
    assert rep['fused_and']['recall@10']['hits'] == 3
    assert rep['fused_and_minus_vector@10']['delta'] == pytest.approx(0.25)
    assert rep['bar_fused_recall10_not_below_vector'] is True


def _zip(tmp_path: Path, per_photo: int = 6, photos: int = 60) -> Path:
    anns = [
        {'id': pid * 100 + i, 'image_id': pid, 'caption': f'  a   photo {pid} caption {i}\n'}
        for pid in range(1, photos + 1)
        for i in range(per_photo)
    ]
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr('annotations/captions_val2017.json', json.dumps({'annotations': anns}))
    return path


def test_same_seed_gives_the_same_queries(tmp_path: Path) -> None:
    caps = qs.load_captions(_zip(tmp_path))
    a = qs.select_queries(caps, 10, seed=1)
    assert a == qs.select_queries(caps, 10, seed=1)
    assert a != qs.select_queries(caps, 10, seed=2)
    assert len({q['coco_id'] for q in a}) == 10
    assert all(q['text'] == caps[q['coco_id']][q['caption_index']] for q in a)


def test_query_caption_is_not_searchable_but_others_are(tmp_path: Path) -> None:
    caps = qs.load_captions(_zip(tmp_path))
    q = qs.select_queries(caps, 3, seed=1)
    docs = qs.photo_documents(caps, q)
    for item in q:
        assert item['text'] not in docs[item['coco_id']]
        assert len(docs[item['coco_id']].split(' a photo')) >= 5
    other = next(p for p in caps if p not in {x['coco_id'] for x in q})
    assert docs[other] == ' '.join(caps[other])


def test_unknown_words_occur_in_no_caption() -> None:
    vocab = {'dog', 'quasarlike', 'cat'}
    words = qs.unknown_word_queries(vocab, 50, seed=3)
    assert len(words) == 50
    assert 'quasar' not in words
    assert words == qs.unknown_word_queries(vocab, 50, seed=3)
    with pytest.raises(ValueError, match='candidate words'):
        qs.unknown_word_queries({'x'}, 10_000)


def test_copy_sql_escapes_and_matches_the_schema() -> None:
    vec = np.ones((1, 2), dtype=np.float32)
    sql = db.copy_sql([7], {7: 'a\tb\\c'}, vec, [{'qid': 0, 'kind': 'caption', 'text': 'x'}], vec)
    assert '7\ta b\\\\c\t[1,1]' in sql
    assert sql.count('\\.') == 2


def test_hnsw_settings_are_the_chapter_two_ones() -> None:
    assert 'm = 16' in db.INDEX_SQL
    assert 'ef_construction = 128' in db.INDEX_SQL
    assert 'halfvec_ip_ops' in db.INDEX_SQL
    assert f'hnsw.ef_search = {db.EF_SEARCH}' in db._VECTOR_SQL


def test_ranked_lists_parses_json_rows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = '\n'.join(
        json.dumps({'arm': arm, 'qid': 0, 'ids': [1, 2]})
        for arm in ('vector', 'text_and', 'text_or')
    )
    monkeypatch.setattr(db, 'run_psql', lambda *_a, **_k: 'NOTICE\n' + rows + '\n')
    assert db.ranked_lists(tmp_path, 5)['text_or'] == {0: [1, 2]}
    monkeypatch.setattr(db, 'run_psql', lambda *_a, **_k: '')
    with pytest.raises(RuntimeError):
        db.ranked_lists(tmp_path, 5)


def test_schema_creates_the_vector_extension_before_halfvec() -> None:
    assert db.SCHEMA_SQL.index('CREATE EXTENSION IF NOT EXISTS vector') < db.SCHEMA_SQL.index(
        'halfvec'
    )
