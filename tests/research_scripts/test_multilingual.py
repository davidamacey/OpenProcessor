"""Run RQ4 (scripts/research/multilingual): the metric, the held-out rule and the bootstrap, each value worked out beside it."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.research.multilingual import distil, score, translate, vectors


if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------- recall at k


def test_ranks_and_recall_on_a_hand_made_ranking() -> None:
    """Four queries against four photos; the true photo of query i is photo i.

    Similarity rows (query by photo) and the rank of the true photo (photos scoring strictly higher):
      q0: [0.9, 0.5, 0.1, 0.0]  true 0.9 -> rank 0
      q1: [0.8, 0.7, 0.2, 0.1]  true 0.7 -> rank 1
      q2: [0.9, 0.8, 0.7, 0.6]  true 0.7 -> rank 2
      q3: [0.9, 0.8, 0.7, 0.1]  true 0.1 -> rank 3
    """
    sims = np.array(
        [[0.9, 0.5, 0.1, 0.0], [0.8, 0.7, 0.2, 0.1], [0.9, 0.8, 0.7, 0.6], [0.9, 0.8, 0.7, 0.1]]
    )
    r = score.ranks_from_similarities(sims, np.arange(4))
    assert r.tolist() == [0, 1, 2, 3]
    assert score.recall_at(r, 1) == pytest.approx(0.25)
    assert score.recall_at(r, 2) == pytest.approx(0.5)
    assert score.recall_at(r, 3) == pytest.approx(0.75)
    assert score.recall_at(r, 10) == pytest.approx(1.0)


def test_ranks_chunked_equals_whole() -> None:
    rng = np.random.default_rng(0)
    q = rng.normal(size=(50, 8)).astype(np.float32)
    g = rng.normal(size=(30, 8)).astype(np.float32)
    truth = rng.integers(0, 30, size=50)
    whole = score.ranks_from_similarities(q @ g.T, truth)
    assert score.ranks(q, g, truth, chunk=7).tolist() == whole.tolist()


def test_recall_counts_the_number_of_queries() -> None:
    block = score.recall_block(np.array([0, 1, 12, 4]), ks=(1, 5, 10))
    assert block['n'] == 4
    assert block['recall_at_1']['k'] == 1
    assert block['recall_at_5']['k'] == 3
    assert block['recall_at_10']['k'] == 3
    low, high = block['recall_at_10']['wilson95']
    assert low < 0.75 < high


# ---------------------------------------------------------------- the paired bootstrap


def test_bootstrap_of_two_equal_systems_is_around_zero() -> None:
    rng = np.random.default_rng(3)
    hits = (rng.random(400) < 0.6).astype(float)
    diff = score.paired_bootstrap(hits, hits.copy(), 'difference', resamples=500, seed=4)
    assert diff['point'] == 0.0
    assert diff['low95'] <= 0.0 <= diff['high95']
    ratio = score.paired_bootstrap(hits, hits.copy(), 'ratio', resamples=500, seed=4)
    assert ratio['point'] == 1.0
    assert ratio['low95'] <= 1.0 <= ratio['high95']


def test_bootstrap_of_two_equal_rate_systems_with_different_hits_contains_zero() -> None:
    rng = np.random.default_rng(5)
    a = (rng.random(600) < 0.5).astype(float)
    b = (rng.random(600) < 0.5).astype(float)
    d = score.paired_bootstrap(a, b, 'difference', resamples=1000, seed=4)
    assert d['low95'] < 0.0 < d['high95']


def test_bootstrap_of_a_clearly_better_system_excludes_zero() -> None:
    a = np.ones(300)
    b = np.concatenate([np.ones(150), np.zeros(150)])
    d = score.paired_bootstrap(a, b, 'difference', resamples=500, seed=4)
    assert d['point'] == pytest.approx(0.5)
    assert d['low95'] > 0.0


def test_per_photo_pairing_aligns_on_photo_not_on_position() -> None:
    a_ids, a_hits = ['p2', 'p1', 'p3'], np.array([1.0, 0.0, 1.0])
    b_ids, b_hits = ['p1', 'p3', 'p2'], np.array([0.0, 0.0, 1.0])
    a, b = score.paired_per_photo(a_ids, a_hits, b_ids, b_hits)
    assert a.tolist() == [0.0, 1.0, 1.0]
    assert b.tolist() == [0.0, 1.0, 0.0]


def test_per_photo_pairing_averages_several_captions_of_one_photo() -> None:
    a, b = score.paired_per_photo(
        ['p1', 'p1', 'p2'], np.array([1.0, 0.0, 1.0]), ['p1', 'p2'], np.array([1.0, 0.0])
    )
    assert a.tolist() == [0.5, 1.0]
    assert b.tolist() == [1.0, 0.0]


# ---------------------------------------------------------------- the bar


def test_bar_needs_english_within_002_and_each_language_at_080() -> None:
    langs = {'es': 0.80, 'fr': 0.90, 'de': 0.7999}
    out = score.evaluate_bar(today_english=0.50, english_route=0.49, ratios=langs)
    assert out['english_ok'] is True
    assert out['languages'] == {'es': True, 'fr': True, 'de': False}
    assert out['passes'] is False
    ok = score.evaluate_bar(0.50, 0.49, {'es': 0.80, 'fr': 0.81})
    assert ok['passes'] is True
    far = score.evaluate_bar(0.50, 0.47, {'es': 0.9})
    assert far['english_ok'] is False
    assert far['passes'] is False


def test_prefer_arm_b_when_both_pass() -> None:
    assert score.choose_arm({'A': True, 'B': True}) == 'B'
    assert score.choose_arm({'A': True, 'B': False}) == 'A'
    assert score.choose_arm({'A': False, 'B': False}) is None
    assert score.choose_arm({'A': False}) is None


def test_student_english_drop_over_005_is_a_stop() -> None:
    assert score.student_stop(today_english=0.60, student_english=0.54) is True
    assert score.student_stop(today_english=0.60, student_english=0.56) is False


# ---------------------------------------------------------------- held out of training


def _coco(images: list[tuple[int, str, str]]) -> dict:
    return {
        'images': [{'id': i, 'flickr_url': u} for i, u, _ in images],
        'annotations': [{'image_id': i, 'id': i * 10, 'caption': c} for i, _, c in images],
    }


XM_FLICKR = {'8644566109'}
XM_TEXTS = {distil.normalise_caption('A dog runs on the beach.')}


def test_flickr_id_is_the_numeric_photo_id() -> None:
    assert (
        distil.flickr_photo_id('http://farm9.staticflickr.com/8186/8119368305_4e622c8349_z.jpg')
        == '8119368305'
    )
    assert (
        distil.flickr_photo_id('https://farm4.staticflickr.com/8524/8644566109_195e8db6db_o.jpg')
        == '8644566109'
    )


def test_normalised_caption_ignores_case_and_punctuation() -> None:
    assert distil.normalise_caption('  A Dog, runs!  ') == distil.normalise_caption('a dog runs')


def test_training_captions_never_hold_an_xm3600_photo_or_caption() -> None:
    """40 images: 10 are XM3600 photos, 10 carry only an XM3600 caption, 20 are free. Asking for all 20 forces the
    draw past every banned image, so a rule that did not skip them would pick one."""
    images = []
    for i in range(1, 41):
        flickr = '8644566109' if i <= 10 else f'{1000 + i}'
        caption = 'a DOG runs on the beach' if 10 < i <= 20 else f'caption number {i}'
        images.append((i, f'http://farm1.staticflickr.com/1/{flickr}_aa_z.jpg', caption))
    train, held = distil.select_training_captions(
        _coco(images), n_train=15, n_heldout=5, seed=4, xm_flickr_ids=XM_FLICKR, xm_texts=XM_TEXTS
    )
    train_ids = {r['image_id'] for r in train}
    held_ids = {r['image_id'] for r in held}
    assert train_ids | held_ids == set(range(21, 41))
    assert train_ids.isdisjoint(held_ids)
    assert (len(train), len(held)) == (15, 5)
    distil.check_held_out(train + held, XM_FLICKR, XM_TEXTS)


def test_check_held_out_refuses_an_xm3600_photo_and_an_xm3600_caption() -> None:
    bad_photo = [{'image_id': 2, 'flickr_id': '8644566109', 'caption': 'A bus.'}]
    bad_text = [{'image_id': 3, 'flickr_id': '333', 'caption': 'a dog runs on the beach'}]
    with pytest.raises(distil.HeldOutError):
        distil.check_held_out(bad_photo, XM_FLICKR, XM_TEXTS)
    with pytest.raises(distil.HeldOutError):
        distil.check_held_out(bad_text, XM_FLICKR, XM_TEXTS)


def test_selection_is_the_same_for_the_same_seed() -> None:
    doc = _coco(
        [(i, f'http://farm1.staticflickr.com/1/{i}_aa_z.jpg', f'caption {i}') for i in range(1, 60)]
    )
    one = distil.select_training_captions(doc, 10, 3, 4, frozenset(), frozenset())
    two = distil.select_training_captions(doc, 10, 3, 4, frozenset(), frozenset())
    other = distil.select_training_captions(doc, 10, 3, 5, frozenset(), frozenset())
    assert one == two
    assert one != other


def test_too_few_captions_is_an_error_not_a_short_set() -> None:
    doc = _coco([(1, 'http://farm1.staticflickr.com/1/111_aa_z.jpg', 'A cat.')])
    with pytest.raises(ValueError, match='only 1'):
        distil.select_training_captions(doc, 5, 0, 4, frozenset(), frozenset())


def test_xm3600_texts_and_flickr_ids_are_read_from_the_pins(tmp_path: Path) -> None:
    zpath = _captions_zip(tmp_path)
    texts = distil.xm_caption_texts(zpath)
    assert distil.normalise_caption('A dog runs on the beach.') in texts
    assert distil.normalise_caption('Un perro corre por la playa.') in texts
    attr = tmp_path / 'attr.csv'
    attr.write_text(
        'ImageID,OriginalURL\nimg1,https://farm4.staticflickr.com/8524/8644566109_195e8db6db_o.jpg\n'
    )
    assert distil.xm_flickr_ids(attr) == {'8644566109'}


# ---------------------------------------------------------------- the data


def _captions_zip(tmp_path: Path) -> Path:
    rows = [
        {
            'image/key': 'img1',
            'en': {'caption': ['A dog runs on the beach.', 'A dog.']},
            'es': {'caption': ['Un perro corre por la playa.', 'Un perro.']},
            'zh': {'caption': ['一只狗在海滩上奔跑']},
            'fr': {'caption': ['Un chien.']},
        },
        {
            'image/key': 'img2',
            'en': {'caption': ['A bus.']},
            'es': {'caption': ['Un autobus.']},
            'zh': {'caption': ['一辆公共汽车']},
            'fr': {'caption': ['Un bus.']},
        },
        {
            'image/key': 'img3',
            'en': {'caption': ['A cat.']},
            'es': {'caption': ['Un gato.']},
            'zh': {'caption': ['一只猫']},
            'fr': {'caption': ['Un chat.']},
        },
    ]
    path = tmp_path / 'captions.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('captions.jsonl', '\n'.join(json.dumps(r) for r in rows) + '\n')
    return path


def test_captions_come_for_present_photos_only_first_caption_by_default(tmp_path: Path) -> None:
    out = vectors.read_captions(
        _captions_zip(tmp_path), ('es', 'zh'), photo_ids={'img1', 'img3'}, per_photo=1
    )
    assert sorted(out) == ['en', 'es', 'zh']
    assert [(q.image_id, q.text) for q in out['es']] == [
        ('img1', 'Un perro corre por la playa.'),
        ('img3', 'Un gato.'),
    ]
    assert [q.key for q in out['en']] == ['img1:0', 'img3:0']


def test_two_captions_per_photo_when_asked(tmp_path: Path) -> None:
    out = vectors.read_captions(_captions_zip(tmp_path), ('es',), {'img1'}, per_photo=2)
    assert [q.key for q in out['es']] == ['img1:0', 'img1:1']


def test_all_languages_means_every_language_but_english(tmp_path: Path) -> None:
    found = vectors.caption_languages(_captions_zip(tmp_path))
    assert found == ('es', 'fr', 'zh')
    assert vectors.parse_languages('all', found) == ('es', 'fr', 'zh')
    assert vectors.parse_languages('es, fr,es', found) == ('es', 'fr')
    with pytest.raises(ValueError, match='en'):
        vectors.parse_languages('en,es', found)
    with pytest.raises(ValueError, match='xx'):
        vectors.parse_languages('xx', found)


def test_photo_status_never_fakes_a_missing_photo(tmp_path: Path) -> None:
    images = tmp_path / 'images'
    images.mkdir()
    for name in ('a', 'b'):
        (images / f'{name}.jpg').write_bytes(b'x')
    pin = {
        'missing': ['c'],
        'photos': [
            {'image_id': 'a', 'source': 'x'},
            {'image_id': 'b', 'source': 'x'},
            {'image_id': 'c', 'source': 'missing'},
            {'image_id': 'd', 'source': 'x'},
        ],
    }
    status = vectors.photo_status(pin, images)
    assert status.present == ['a', 'b']
    assert status.missing == ['c']
    assert status.absent_on_disk == ['d']


def test_default_languages_are_the_cards_five() -> None:
    assert vectors.DEFAULT_LANGUAGES == ('es', 'fr', 'de', 'pt', 'zh')


# ---------------------------------------------------------------- translation requests


class _Tok:
    def __init__(self, known: set[str]) -> None:
        self.known = known
        self.unk_token_id = 2

    def convert_tokens_to_ids(self, token: str) -> int:
        return 7 if token in self.known else 2


def test_madlad_prompt_and_target_token_check() -> None:
    assert translate.madlad_prompt('en', 'Un perro') == '<2en> Un perro'
    translate.require_target_token(_Tok({'<2es>', '<2zh>'}), ['es', 'zh'])
    with pytest.raises(ValueError, match='<2xx>'):
        translate.require_target_token(_Tok({'<2es>'}), ['es', 'xx'])


def test_length_batches_keep_every_index_once_and_group_by_length() -> None:
    texts = ['aaaa', 'b', 'cc', 'dddddd', 'e']
    batches = translate.length_batches(texts, 2)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == [0, 1, 2, 3, 4]
    assert [len(texts[i]) for i in flat] == sorted(len(t) for t in texts)
    assert all(len(b) <= 2 for b in batches)


def test_vlm_request_is_text_only_greedy_and_thinking_off() -> None:
    kwargs = translate.vlm_request('some-model', 'es', 'Un perro')
    assert kwargs['temperature'] == 0
    assert kwargs['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
    roles = [m['role'] for m in kwargs['messages']]
    assert roles == ['system', 'user']
    assert 'Spanish' in kwargs['messages'][0]['content']
    assert kwargs['messages'][1]['content'] == 'Un perro'
    assert all(isinstance(m['content'], str) for m in kwargs['messages'])
    assert kwargs['response_format'] == {'type': 'json_object'}
    assert kwargs['messages'][0]['content'].endswith(
        ' Reply with a JSON object {"english": "..."}.'
    )


@pytest.mark.parametrize(
    'reply',
    [
        '{"caption": "x"}',
        'The user wants me to translate',
        '',
        None,
        '{"english": ""}',
        '{"english": 4}',
        '[1]',
    ],
)
def test_vlm_unusable_reply_is_empty(reply: str | None) -> None:
    assert translate.parse_reply(reply) == ''


def test_vlm_reply_is_trimmed_of_quotes_and_blank_lines() -> None:
    assert translate.parse_reply('{"english": " A dog on the beach. "}') == 'A dog on the beach.'


class _Client:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.chat = self
        self.completions = self

    def create(self, **kw: object) -> object:
        text = kw['messages'][1]['content']  # type: ignore[index]
        self.sent.append(text)
        msg = type('M', (), {'content': json.dumps({'english': f'en {text}'})})
        return type('R', (), {'choices': [type('C', (), {'message': msg})]})


def test_vlm_resume_does_not_send_rows_in_the_partial_file_again(tmp_path: Path) -> None:
    rows = [{'key': f'k{i}', 'lang': 'es', 'source': f't{i}'} for i in range(4)]
    partial = tmp_path / 'A_vlm.partial.jsonl'
    partial.write_text(
        json.dumps({'key': 'k0', 'text': 'kept 0', 'raw': 'r'}) + '\n'
        + json.dumps({'key': 'k2', 'text': 'kept 2', 'raw': 'r'}) + '\n'
    )  # fmt: skip
    client = _Client()
    translate.vlm_translate_resumable(client, 'm', rows, 2, partial)
    assert sorted(client.sent) == ['t1', 't3']
    assert [r['text'] for r in rows] == ['kept 0', 'en t1', 'kept 2', 'en t3']
    saved = [json.loads(x)['key'] for x in partial.read_text().splitlines()]
    assert sorted(saved) == ['k0', 'k1', 'k2', 'k3']


def test_catalogue_row_is_read_at_run_time(tmp_path: Path) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter='\t', lineterminator='\n')
    buf.write('# a comment\n')
    w.writerow(['id', 'hf_repo', 'licence', 'status', 'rank', 'revision'])
    w.writerow(['m-one', 'org/One', 'Apache-2.0', 'tested', '100', 'abc'])
    path = tmp_path / 'catalog.tsv'
    path.write_text(buf.getvalue())
    row = translate.catalogue_row(path, 'm-one')
    assert row['hf_repo'] == 'org/One'
    assert row['revision'] == 'abc'
    with pytest.raises(KeyError):
        translate.catalogue_row(path, 'nope')


# ---------------------------------------------------------------- the whole scoring path on a synthetic folder


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_run_scores_a_synthetic_output_folder(tmp_path: Path) -> None:
    """20 photos with orthogonal-ish vectors. English and the translated Spanish queries are the photo's own vector
    (recall 1.0); the student's Spanish is the right vector for 16 of 20 photos and a wrong one for 4 (recall 0.8)."""
    from scripts.research.utility_probe import fit

    rng = np.random.default_rng(1)
    ids = [f'p{i:02d}' for i in range(20)]
    for key in vectors.PRODUCT_KEYS:
        gallery = _unit(np.eye(20, 32) + 0.01 * rng.normal(size=(20, 32)))
        np.savez(fit.vector_path(tmp_path, key), ids=np.array(ids), vectors=gallery)
        keys = [f'{i}:0' for i in ids]
        for arm, lang, wrong in (
            ('today', 'en', 0),
            ('A_madlad', 'es', 0),
            ('B', 'en', 0),
            ('B', 'es', 4),
        ):
            q = gallery.copy()
            q[:wrong] = gallery[wrong : 2 * wrong][::-1] if wrong else q[:0]
            vectors.write_qvec(vectors.qvec_path(tmp_path, arm, key, lang), keys, ids, q)
    result = score.run(tmp_path, ['es'], [])
    enc = result['encoders'][vectors.PRODUCT_KEYS[0]]
    assert enc['today_english']['recall_at_10']['rate'] == 1.0
    assert enc['arms']['A_madlad']['languages']['es']['recall_at_1']['rate'] == 1.0
    b_es = enc['arms']['B']['languages']['es']
    assert b_es['recall_at_1']['rate'] == pytest.approx(0.8)
    assert (
        0.8 <= b_es['ratio_at_10']['point'] < 1.0
    )  # the 4 wrong queries can only lower recall at 10
    assert enc['arms']['A_vlm']['not_run'] == ['es']
    assert (
        enc['arms']['A_vlm']['bar']['english_kept']['passes'] is False
    )  # not complete: never a pass by default
    assert enc['arms']['A_madlad']['bar']['english_kept']['passes'] is True
    assert enc['chosen_arm'] == 'B'  # both A (madlad) and B pass; B is preferred
    tables = score.render_tables(result)
    assert '| B | es | 20 |' in tables
