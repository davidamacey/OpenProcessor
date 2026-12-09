"""Run RQ4: the XM3600 queries and photos, and the vectors of both product encoders and the reference encoders.

The note is ``docs/research/multilingual_search_eval.md``. Everything here that needs a model is imported inside the
function that uses it, so the pure parts (captions, languages, photo status) run in the test environment.

    vectors.py dry-run --captions-zip Z --manifest M --images-dir D     # counts only; no model, no GPU
    vectors.py images --captions-zip Z --manifest M --images-dir D --out-dir O --device cuda:0
    vectors.py embed --texts T.jsonl --arm NAME --out-dir O --device cuda:0   # today's tower, both encoders
    vectors.py reference --name siglip2 --captions-zip Z ... --out-dir O --device cuda:0   # arm C

The two product encoders are the research loaders of ``scripts/research/near_dup/encode.py`` for the photos
(through ``scripts/research/utility_probe/fit.extract_vectors``, which caches one file per encoder) and the export
loaders of export/clip_loaders.py (``load_pe_clip``, ``load_mobileclip_model``) for text, as the product's towers are built.
Documentation read: https://huggingface.co/docs/transformers/model_doc/siglip2 (``padding="max_length"`` is how the
model was trained) and the cards of the two reference models cited in the note.

Data roots are arguments or environment variables (``MULTILINGUAL_CAPTIONS_ZIP``, ``MULTILINGUAL_XM3600_DIR``,
``MULTILINGUAL_OUT``); the tree holds no machine path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

SEED = 4
ENGLISH = 'en'
DEFAULT_LANGUAGES = ('es', 'fr', 'de', 'pt', 'zh')
"""The card's default five (owner question 2 unanswered); ``--languages`` replaces them."""
PRODUCT_KEYS = ('pe_core_l14_336@1', 'mobileclip2_s2@2')
TEXT_BATCH = 512
DEFAULT_MANIFEST = _REPO_ROOT / 'scripts' / 'datasets' / 'manifests' / 'xm3600.json'


@dataclass(frozen=True)
class Query:
    """One caption used as a search query; its photo is the only right answer."""

    key: str
    """``<image id>:<caption index>``."""
    image_id: str
    lang: str
    text: str


@dataclass(frozen=True)
class PhotoStatus:
    present: list[str]
    missing: list[str]
    """Flagged ``missing`` in the pin by RQ0 (Flickr rate limit): never substituted."""
    absent_on_disk: list[str]
    """In the pin as fetched but not on disk now."""


@dataclass(frozen=True)
class Reference:
    """A natively multilingual image encoder of arm C."""

    name: str
    hub_id: str
    revision: str
    licence: str
    text_length: int
    """``padding="max_length"`` length the model was trained with."""
    numbers_only: bool


REFERENCES: dict[str, Reference] = {
    r.name: r
    for r in (
        Reference(
            'siglip2',
            'google/siglip2-so400m-patch16-384',
            'dd658faac399427308559e2c3ac1e99cbe43845d',
            'Apache-2.0',
            64,
            False,
        ),
        Reference(
            'metaclip2',
            'facebook/metaclip-2-worldwide-l14',
            'f48c6b1784e33f2211894af4d9f1f08381f04f12',
            'CC BY-NC 4.0',
            77,
            True,
        ),
    )
}


# ------------------------------------------------------------------ data


def env_path(name: str) -> Path:
    """A data root from the environment; refuses to guess a machine path."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f'set {name} or pass the matching argument')
    return Path(value)


def photo_status(pin: dict[str, Any], images_dir: Path) -> PhotoStatus:
    """The photos of the pin that can be a gallery item: fetched and on disk. The rest are listed, not faked."""
    flagged = set(pin.get('missing', []))
    present: list[str] = []
    missing: list[str] = []
    absent: list[str] = []
    for photo in pin['photos']:
        image_id = photo['image_id']
        if image_id in flagged or photo.get('source') == 'missing':
            missing.append(image_id)
        elif (images_dir / f'{image_id}.jpg').is_file():
            present.append(image_id)
        else:
            absent.append(image_id)
    return PhotoStatus(sorted(present), sorted(missing), sorted(absent))


def _caption_lines(captions_zip: Path) -> Iterable[dict[str, Any]]:
    with zipfile.ZipFile(captions_zip) as z, z.open('captions.jsonl') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def caption_languages(captions_zip: Path) -> tuple[str, ...]:
    """Every language of the captions file but English, sorted (35 in XM3600)."""
    for row in _caption_lines(captions_zip):
        return tuple(sorted(k for k, v in row.items() if isinstance(v, dict) and k != ENGLISH))
    return ()


def parse_languages(text: str, available: Sequence[str]) -> tuple[str, ...]:
    """``es,fr`` or ``all``; English is the baseline and never one of the languages."""
    if text.strip() == 'all':
        return tuple(available)
    out: list[str] = []
    for code in (c.strip() for c in text.split(',')):
        if not code:
            continue
        if code == ENGLISH:
            raise ValueError('en is the baseline, not one of the languages')
        if code not in available:
            raise ValueError(f'no captions in language {code!r}')
        if code not in out:
            out.append(code)
    return tuple(out)


def read_captions(
    captions_zip: Path, languages: Sequence[str], photo_ids: set[str], per_photo: int = 1
) -> dict[str, list[Query]]:
    """English and ``languages``: the first ``per_photo`` captions of each present photo, sorted by photo id."""
    wanted = [ENGLISH, *languages]
    out: dict[str, list[Query]] = {lang: [] for lang in wanted}
    for row in _caption_lines(captions_zip):
        image_id = row['image/key']
        if image_id not in photo_ids:
            continue
        for lang in wanted:
            for i, text in enumerate(row[lang]['caption'][:per_photo]):
                out[lang].append(Query(f'{image_id}:{i}', image_id, lang, text))
    for queries in out.values():
        queries.sort(key=lambda q: q.key)
    return out


def count_report(
    status: PhotoStatus, queries: dict[str, list[Query]], expected_photos: int
) -> dict[str, Any]:
    return {
        'photos_in_pin': expected_photos,
        'present': len(status.present),
        'missing_flagged': len(status.missing),
        'absent_on_disk': len(status.absent_on_disk),
        'queries': {lang: len(qs) for lang, qs in queries.items()},
    }


# ------------------------------------------------------------------ files


def qvec_path(out_dir: Path, arm: str, encoder: str, lang: str) -> Path:
    return out_dir / 'qvec' / arm / encoder.replace('@', '_at_') / f'{lang}.npz'


def write_qvec(path: Path, keys: Sequence[str], image_ids: Sequence[str], vecs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, keys=np.array(keys), image_ids=np.array(image_ids), vectors=vecs)


def read_qvec(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with np.load(path) as f:
        return f['keys'].tolist(), f['image_ids'].tolist(), f['vectors']


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


# ------------------------------------------------------------------ product encoders (research venv, GPU)


def photo_vectors(
    ids: Sequence[str], images_dir: Path, out_dir: Path, device: str, batch: int, threads: int
) -> None:
    """Both product encoders' vectors of the photos; stored vectors in ``out_dir`` are reused, not recomputed."""
    from scripts.research.utility_probe import fit

    rows = [
        fit.Row(i, str(images_dir / f'{i}.jpg'), 'xm3600', 'ordinary', frozenset()) for i in ids
    ]
    fit.extract_vectors(rows, out_dir, device, batch, threads)


def encode_texts(
    model_key: str, texts: Sequence[str], device: str, batch: int = TEXT_BATCH
) -> np.ndarray:
    """Unit-length text vectors from the product tower of ``model_key`` (the export loaders of export/clip_loaders.py), loaded once.

    ``utility_probe.fit.encode_phrases`` does the same for a short list but reloads the tower and encodes one
    batch; the teacher vectors of 20,000 captions need chunks.
    """
    import torch

    sys.path.insert(0, str(_REPO_ROOT / 'export'))
    out: list[np.ndarray] = []
    with torch.inference_mode():
        if model_key.startswith('pe_core'):
            from clip_loaders import load_pe_clip

            ckpt = os.environ.get('PE_CHECKPOINT')
            clip, tokenizer = load_pe_clip(checkpoint_path=Path(ckpt) if ckpt else None)
            clip = clip.to(device)
            for i in range(0, len(texts), batch):
                tokens = tokenizer(list(texts[i : i + batch])).to(device)
                out.append(clip.encode_text(tokens, normalize=True).float().cpu().numpy())
        else:
            import open_clip
            from clip_loaders import load_mobileclip_model

            model: Any = load_mobileclip_model(
                'MobileCLIP2-S2', os.environ['FG_MOBILECLIP_CKPT']
            ).to(device)
            tokenizer = open_clip.get_tokenizer('MobileCLIP2-S2')
            for i in range(0, len(texts), batch):
                tokens = tokenizer(list(texts[i : i + batch])).to(device)
                out.append(model.encode_text(tokens, normalize=True).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0), dtype=np.float32)


def embed_queries(
    rows: Sequence[dict[str, Any]], arm: str, out_dir: Path, device: str, keys: Sequence[str]
) -> None:
    """Embed ``rows`` (``key``, ``image_id``, ``lang``, ``text``) with today's tower of each encoder, one file per language."""
    langs = sorted({r['lang'] for r in rows})
    for model_key in keys:
        vecs = encode_texts(model_key, [r['text'] for r in rows], device)
        for lang in langs:
            idx = [i for i, r in enumerate(rows) if r['lang'] == lang]
            write_qvec(
                qvec_path(out_dir, arm, model_key, lang),
                [rows[i]['key'] for i in idx],
                [rows[i]['image_id'] for i in idx],
                vecs[idx],
            )
            sys.stdout.write(f'{arm} {model_key} {lang}: {len(idx)} queries\n')


# ------------------------------------------------------------------ arm C: the reference encoders


def _features(out: Any) -> Any:
    """transformers 5 returns a ``BaseModelOutputWithPooling`` from ``get_*_features``; its pooler output is the vector."""
    return out if hasattr(out, 'shape') else out.pooler_output


def reference_vectors(
    ref: Reference,
    image_paths: Sequence[str],
    queries: dict[str, list[Query]],
    device: str,
    batch: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Unit-length image vectors and, per language, query vectors of one reference model (arm C)."""
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(
        ref.hub_id, revision=ref.revision, dtype=torch.float16, device_map=device
    )
    processor = AutoProcessor.from_pretrained(ref.hub_id, revision=ref.revision)

    def norm(x: Any) -> np.ndarray:
        return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    images: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(image_paths), batch):
            pics = []
            for p in image_paths[i : i + batch]:
                with Image.open(p) as im:
                    pics.append(im.convert('RGB'))
            inputs = processor(images=pics, return_tensors='pt').to(device)
            inputs = {
                k: v.to(torch.float16) if v.is_floating_point() else v for k, v in inputs.items()
            }
            images.append(norm(_features(model.get_image_features(**inputs))))
        texts: dict[str, np.ndarray] = {}
        for lang, qs in queries.items():
            parts = []
            for i in range(0, len(qs), TEXT_BATCH):
                tok = processor(
                    text=[q.text for q in qs[i : i + TEXT_BATCH]],
                    padding='max_length',
                    max_length=ref.text_length,
                    truncation=True,
                    return_tensors='pt',
                ).to(device)
                parts.append(norm(_features(model.get_text_features(**tok))))
            texts[lang] = np.concatenate(parts)
    return np.concatenate(images), texts


# ------------------------------------------------------------------ command line


def add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        '--captions-zip',
        type=Path,
        default=None,
        help='XM3600 captions.zip (env MULTILINGUAL_CAPTIONS_ZIP)',
    )
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='the RQ0 pin of XM3600')
    p.add_argument(
        '--images-dir',
        type=Path,
        default=None,
        help='XM3600 images folder (env MULTILINGUAL_XM3600_DIR/images)',
    )
    p.add_argument('--languages', default=','.join(DEFAULT_LANGUAGES), help="comma list or 'all'")
    p.add_argument('--captions-per-photo', type=int, default=1)


def load_data(
    args: argparse.Namespace,
) -> tuple[PhotoStatus, dict[str, list[Query]], dict[str, Any]]:
    zip_path = args.captions_zip or env_path('MULTILINGUAL_CAPTIONS_ZIP')
    images = args.images_dir or env_path('MULTILINGUAL_XM3600_DIR') / 'images'
    pin = json.loads(args.manifest.read_text())
    status = photo_status(pin, images)
    langs = parse_languages(args.languages, caption_languages(zip_path))
    queries = read_captions(zip_path, langs, set(status.present), args.captions_per_photo)
    return status, queries, count_report(status, queries, len(pin['photos']))


def _out_dir(args: argparse.Namespace) -> Path:
    return args.out_dir or env_path('MULTILINGUAL_OUT')


def _cmd_dry_run(args: argparse.Namespace) -> int:
    _, _, report = load_data(args)
    sys.stdout.write(json.dumps(report, indent=1) + '\n')
    return 0


def _cmd_images(args: argparse.Namespace) -> int:
    status, _, _ = load_data(args)
    images = args.images_dir or env_path('MULTILINGUAL_XM3600_DIR') / 'images'
    photo_vectors(status.present, images, _out_dir(args), args.device, args.batch, args.threads)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.texts)
    keys = PRODUCT_KEYS if args.encoder == 'both' else (args.encoder,)
    embed_queries(rows, args.arm, _out_dir(args), args.device, keys)
    return 0


def _cmd_english(args: argparse.Namespace) -> int:
    """The English queries and, with ``--all-languages``, every caption, as a texts file for ``embed``."""
    _, queries, _ = load_data(args)
    wanted = [ENGLISH] if not args.native else list(queries)
    rows = [
        {'key': q.key, 'image_id': q.image_id, 'lang': q.lang, 'text': q.text}
        for lang in wanted
        for q in queries[lang]
    ]
    write_jsonl(args.texts, rows)
    sys.stdout.write(f'{len(rows)} queries -> {args.texts}\n')
    return 0


def _cmd_reference(args: argparse.Namespace) -> int:
    zip_path = args.captions_zip or env_path('MULTILINGUAL_CAPTIONS_ZIP')
    args.languages = 'all'
    status, queries, _ = load_data(args)
    images = args.images_dir or env_path('MULTILINGUAL_XM3600_DIR') / 'images'
    ref = REFERENCES[args.name]
    paths = [str(images / f'{i}.jpg') for i in status.present]
    img, texts = reference_vectors(ref, paths, queries, args.device, args.batch)
    out = _out_dir(args)
    (out / 'ref').mkdir(parents=True, exist_ok=True)
    np.savez(out / 'ref' / f'{ref.name}_images.npz', ids=np.array(status.present), vectors=img)
    for lang, qs in queries.items():
        write_qvec(
            qvec_path(out, f'C_{ref.name}', ref.name, lang),
            [q.key for q in qs],
            [q.image_id for q in qs],
            texts[lang],
        )
    sys.stdout.write(
        f'{ref.name}: {len(status.present)} photos, {len(texts)} languages from {zip_path.name}\n'
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('dry-run', help='counts of captions, present and missing photos; no model')
    add_data_args(p)
    p.set_defaults(fn=_cmd_dry_run)

    p = sub.add_parser('images', help='both product encoders: photo vectors (cached)')
    add_data_args(p)
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--threads', type=int, default=8)
    p.set_defaults(fn=_cmd_images)

    p = sub.add_parser(
        'texts', help="write the English (or every) query as a texts file for 'embed'"
    )
    add_data_args(p)
    p.add_argument('--texts', type=Path, required=True)
    p.add_argument(
        '--native', action='store_true', help='every selected language, not English only'
    )
    p.set_defaults(fn=_cmd_english)

    p = sub.add_parser('embed', help="embed a texts file with today's tower of each encoder")
    p.add_argument('--texts', type=Path, required=True, help='jsonl: key, image_id, lang, text')
    p.add_argument('--arm', required=True, help='folder name of the arm, e.g. today, A_madlad')
    p.add_argument('--encoder', choices=['both', *PRODUCT_KEYS], default='both')
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.set_defaults(fn=_cmd_embed)

    p = sub.add_parser('reference', help='arm C: a natively multilingual encoder, all 35 languages')
    add_data_args(p)
    p.add_argument('--name', choices=sorted(REFERENCES), required=True)
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=32)
    p.set_defaults(fn=_cmd_reference)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == '__main__':
    raise SystemExit(main())
