"""Run RQ4, arm B: a multilingual student of each product text tower, by knowledge distillation.

Method: Reimers and Gurevych, "Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation"
(EMNLP 2020, https://aclanthology.org/2020.emnlp-main.365/), as the library documents it
(https://www.sbert.net/examples/sentence_transformer/training/multilingual/README.html and its
``make_multilingual.py``): the frozen English tower is the teacher; the student is trained so that both an English
caption and its translation land on the teacher's vector of the English caption, with mean squared error
(``MSELoss``; columns ``english``, ``non_english``, ``label``). Training is the library's own
``SentenceTransformerTrainer``; there is no hand-written loop. The student is the multilingual MiniLM named in
the note, with a linear projection (no activation) from its width to the teacher's.

    distil.py prepare --coco-annotations-zip Z --captions-zip C --attributions A --out-dir O
    (translate.py train ...)                                   # the five languages, MADLAD, greedy
    distil.py train --encoder pe_core_l14_336@1 --languages es,fr,de,pt,zh --out-dir O --device cuda:0
    distil.py embed --encoder pe_core_l14_336@1 --captions-zip C --out-dir O --device cuda:0

Held out: XM3600 is the test set of the run and never trains. ``select_training_captions`` leaves out every COCO image
whose Flickr photo is an XM3600 photo and every caption whose normalised text is an XM3600 caption of any language;
``check_held_out`` refuses a training row that is left.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.multilingual import vectors


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

SEED = 4
N_TRAIN = 20_000
N_HELDOUT = 1_000
STUDENT_ID = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
STUDENT_REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
MAX_SEQ_LENGTH = 64
BATCH = 128
EPOCHS = 5
LEARNING_RATE = 5e-5
EVAL_STEPS = 200
_FLICKR_ID = re.compile(r'/(\d+)_[0-9a-f]+')


class HeldOutError(Exception):
    """A training row is an XM3600 photo or caption."""


# ------------------------------------------------------------------ the held-out rule (pure)


def normalise_caption(text: str) -> str:
    """Case-folded, punctuation removed, spaces collapsed: two captions are the same when this is equal."""
    kept = ''.join(c for c in text.casefold() if not unicodedata.category(c).startswith('P'))
    return ' '.join(kept.split())


def flickr_photo_id(url: str) -> str:
    match = _FLICKR_ID.search(url)
    if not match:
        raise ValueError(f'no Flickr photo id in {url!r}')
    return match.group(1)


def xm_flickr_ids(attributions_csv: Path) -> set[str]:
    """Flickr photo ids of the XM3600 photos (``OriginalURL`` of its attributions file)."""
    with attributions_csv.open(encoding='utf-8', newline='') as f:
        return {flickr_photo_id(r['OriginalURL']) for r in csv.DictReader(f)}


def xm_caption_texts(captions_zip: Path) -> set[str]:
    """Normalised text of every XM3600 caption in every language."""
    out: set[str] = set()
    with zipfile.ZipFile(captions_zip) as z, z.open('captions.jsonl') as f:
        for line in f:
            if not line.strip():
                continue
            for value in json.loads(line).values():
                if isinstance(value, dict):
                    out.update(normalise_caption(c) for c in value['caption'])
    return out


def select_training_captions(
    coco: dict[str, Any],
    n_train: int,
    n_heldout: int,
    seed: int,
    xm_flickr_ids: Collection[str],
    xm_texts: Collection[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``n_train`` and ``n_heldout`` distinct images with one caption each, seeded, XM3600 left out."""
    flickr = {i['id']: flickr_photo_id(i['flickr_url']) for i in coco['images']}
    by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in sorted(coco['annotations'], key=lambda a: a['id']):
        by_image.setdefault(ann['image_id'], []).append(ann)
    rng = random.Random(seed)
    images = sorted(by_image)
    rng.shuffle(images)
    chosen: list[dict[str, Any]] = []
    for image_id in images:
        if flickr[image_id] in xm_flickr_ids:
            continue
        options = [a for a in by_image[image_id] if normalise_caption(a['caption']) not in xm_texts]
        if not options:
            continue
        ann = options[rng.randrange(len(options))]
        chosen.append(
            {'image_id': image_id, 'flickr_id': flickr[image_id], 'caption': ann['caption'].strip()}
        )
        if len(chosen) == n_train + n_heldout:
            break
    if len(chosen) < n_train + n_heldout:
        raise ValueError(
            f'only {len(chosen)} eligible captions for {n_train} train and {n_heldout} held-out'
        )
    return chosen[:n_train], chosen[n_train:]


def check_held_out(
    rows: Sequence[dict[str, Any]], xm_flickr_ids: Collection[str], xm_texts: Collection[str]
) -> None:
    """Raise when a training row (its photo, its English caption or its translation) is XM3600's."""
    for row in rows:
        if row.get('flickr_id') in xm_flickr_ids:
            raise HeldOutError(f'image {row["image_id"]} is an XM3600 photo')
        for field in ('caption', 'text'):
            if field in row and normalise_caption(row[field]) in xm_texts:
                raise HeldOutError(f'{field} of image {row["image_id"]} is an XM3600 caption')


# ------------------------------------------------------------------ commands


def _cmd_prepare(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or vectors.env_path('MULTILINGUAL_OUT')
    zpath = args.coco_annotations_zip or vectors.env_path('MULTILINGUAL_COCO_ANNOTATIONS_ZIP')
    with zipfile.ZipFile(zpath) as z, z.open('annotations/captions_train2017.json') as f:
        coco = json.load(f)
    banned_ids = xm_flickr_ids(
        args.attributions or vectors.env_path('MULTILINGUAL_XM3600_DIR') / 'image_attributions.csv'
    )
    banned_texts = xm_caption_texts(
        args.captions_zip or vectors.env_path('MULTILINGUAL_CAPTIONS_ZIP')
    )
    train, held = select_training_captions(
        coco, args.n_train, args.n_heldout, SEED, banned_ids, banned_texts
    )
    check_held_out(train + held, banned_ids, banned_texts)
    rows = [{**r, 'split': 'train'} for r in train] + [{**r, 'split': 'heldout'} for r in held]
    vectors.write_jsonl(out_dir / 'train_captions.jsonl', rows)
    sys.stdout.write(
        f'{len(train)} train + {len(held)} held-out captions -> {out_dir / "train_captions.jsonl"}\n'
    )
    return 0


def read_pairs(out_dir: Path, languages: Sequence[str], split: str) -> list[dict[str, Any]]:
    """The translated training rows of ``split`` for ``languages``."""
    rows: list[dict[str, Any]] = []
    for lang in languages:
        path = out_dir / 'translations' / f'train_{lang}.jsonl'
        if not path.is_file():
            raise SystemExit(f'{path} is missing: run translate.py train for {lang}')
        rows += [r for r in vectors.read_jsonl(path) if r['split'] == split]
    return rows


def build_student(device: str, dim: int) -> Any:
    """The multilingual MiniLM (transformer and mean pooling of the Hub model) plus a linear projection to ``dim``."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Dense

    base = SentenceTransformer(STUDENT_ID, revision=STUDENT_REVISION, device=device)
    base.max_seq_length = MAX_SEQ_LENGTH
    projection = Dense(base.get_embedding_dimension(), dim, activation_function=None)
    return SentenceTransformer(modules=[base[0], base[1], projection], device=device)


def _cmd_train(args: argparse.Namespace) -> int:
    import numpy as np
    from datasets import Dataset
    from sentence_transformers.sentence_transformer.losses import MSELoss
    from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
    from sentence_transformers.sentence_transformer.training_args import (
        SentenceTransformerTrainingArguments,
    )

    out_dir = args.out_dir or vectors.env_path('MULTILINGUAL_OUT')
    languages = [c for c in args.languages.split(',') if c]
    banned_ids = xm_flickr_ids(
        args.attributions or vectors.env_path('MULTILINGUAL_XM3600_DIR') / 'image_attributions.csv'
    )
    banned_texts = xm_caption_texts(
        args.captions_zip or vectors.env_path('MULTILINGUAL_CAPTIONS_ZIP')
    )
    train = read_pairs(out_dir, languages, 'train')
    held = read_pairs(out_dir, languages, 'heldout')
    if args.limit:
        train, held = train[: args.limit], held[: max(1, args.limit // 10)]
    check_held_out(
        [
            {
                'image_id': r['image_id'],
                'flickr_id': r.get('flickr_id'),
                'caption': r['english'],
                'text': r['text'],
            }
            for r in train + held
        ],
        banned_ids,
        banned_texts,
    )
    english = sorted({r['english'] for r in train + held})
    teacher = vectors.encode_texts(args.encoder, english, args.device)
    row_of = {t: i for i, t in enumerate(english)}

    def dataset(rows: Sequence[dict[str, Any]]) -> Any:
        return Dataset.from_dict(
            {
                'english': [r['english'] for r in rows],
                'non_english': [r['text'] for r in rows],
                'label': [teacher[row_of[r['english']]] for r in rows],
            }
        )

    student = build_student(args.device, int(teacher.shape[1]))
    model_dir = out_dir / 'students' / args.encoder.replace('@', '_at_')
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(model_dir / 'trainer'),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LEARNING_RATE,
        warmup_steps=0.1,
        bf16=args.device.startswith('cuda'),
        eval_strategy='steps',
        eval_steps=EVAL_STEPS,
        save_strategy='no',
        logging_steps=50,
        seed=SEED,
        data_seed=SEED,
        report_to='none',
    )
    trainer = SentenceTransformerTrainer(
        model=student,
        args=training_args,
        train_dataset=dataset(train),
        eval_dataset=dataset(held),
        loss=MSELoss(model=student),
    )
    start = time.perf_counter()
    result = trainer.train()
    seconds = time.perf_counter() - start
    final = trainer.evaluate()
    student.save(str(model_dir / 'model'))
    info = {
        'encoder': args.encoder,
        'student': STUDENT_ID,
        'student_revision': STUDENT_REVISION,
        'parameters': int(sum(p.numel() for p in student.parameters())),
        'output_dim': int(teacher.shape[1]),
        'max_seq_length': int(student.max_seq_length),
        'languages': languages,
        'train_rows': len(train),
        'heldout_rows': len(held),
        'epochs': args.epochs,
        'batch': BATCH,
        'learning_rate': LEARNING_RATE,
        'seed': SEED,
        'train_seconds': round(seconds, 1),
        'train_loss': float(result.training_loss),
        'heldout_loss': float(final['eval_loss']),
        'teacher_norm_mean': float(np.linalg.norm(teacher, axis=1).mean()),
    }
    (model_dir / 'student_info.json').write_text(json.dumps(info, indent=1))
    sys.stdout.write(json.dumps(info) + '\n')
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    from sentence_transformers import SentenceTransformer

    out_dir = args.out_dir or vectors.env_path('MULTILINGUAL_OUT')
    _, queries, _ = vectors.load_data(args)
    student = SentenceTransformer(
        str(out_dir / 'students' / args.encoder.replace('@', '_at_') / 'model'), device=args.device
    )
    for lang, qs in queries.items():
        vecs = student.encode(
            [q.text for q in qs], batch_size=256, convert_to_numpy=True, normalize_embeddings=True
        )
        vectors.write_qvec(
            vectors.qvec_path(out_dir, 'B', args.encoder, lang),
            [q.key for q in qs],
            [q.image_id for q in qs],
            vecs,
        )
        sys.stdout.write(f'B {args.encoder} {lang}: {len(qs)} queries\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser(
        'prepare', help='draw the English training and held-out captions (XM3600 left out)'
    )
    p.add_argument(
        '--coco-annotations-zip',
        type=Path,
        default=None,
        help='annotations_trainval2017.zip (env MULTILINGUAL_COCO_ANNOTATIONS_ZIP)',
    )
    p.add_argument('--captions-zip', type=Path, default=None)
    p.add_argument('--attributions', type=Path, default=None, help='XM3600 image_attributions.csv')
    p.add_argument('--n-train', type=int, default=N_TRAIN)
    p.add_argument('--n-heldout', type=int, default=N_HELDOUT)
    p.add_argument('--out-dir', type=Path, default=None)
    p.set_defaults(fn=_cmd_prepare)

    p = sub.add_parser(
        'train', help='train the student of one encoder from the translated captions'
    )
    p.add_argument('--encoder', choices=list(vectors.PRODUCT_KEYS), required=True)
    p.add_argument('--languages', default=','.join(vectors.DEFAULT_LANGUAGES))
    p.add_argument('--captions-zip', type=Path, default=None)
    p.add_argument('--attributions', type=Path, default=None)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument(
        '--limit', type=int, default=0, help='only the first N training rows (a dry run)'
    )
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.set_defaults(fn=_cmd_train)

    p = sub.add_parser(
        'embed', help='encode the XM3600 queries (English and the languages) with the student'
    )
    vectors.add_data_args(p)
    p.add_argument('--encoder', choices=list(vectors.PRODUCT_KEYS), required=True)
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.set_defaults(fn=_cmd_embed)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == '__main__':
    raise SystemExit(main())
