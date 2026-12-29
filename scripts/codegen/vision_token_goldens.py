#!/usr/bin/env python3
"""The product's token numbers for a corpus of texts, for the engine's tokenizer.

Writes ``tests/fixtures/vision/token_ids.json``. Each case is a text with what the product's two
text towers are fed for it: ``pe`` through ``PEEncoder``'s tokenizer (cleaned, 32 numbers) and
``mobileclip`` through ``clip_text_tokens`` as ``ClipTextEncoder`` calls it (not cleaned, 77).
The tokenizer is built as in the API image, from the files the ``Dockerfile`` downloads
(``vocab.json`` and ``merges.txt``, never ``tokenizer.json``), fetched into the Hugging Face cache
once.

``token_count`` is the length the text would have in an unbounded context, start and end marks
included: above the tower's ``context_length`` the text was cut. ``pe.cleaned`` is the text the
product's cleaning hands to its tokenizer. The engine cleans the same way but for one step of
``ftfy``, the repair of a broken encoding (mojibake): a ``pe`` case with ``known_difference`` is
one whose cleaned text needs that repair, and ``ftfy_steps`` names what ``ftfy`` did to it.

``--check`` exits 1 when the committed file differs (a pre-commit hook).
"""

from __future__ import annotations

import contextlib
import html
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

from _vision_files import render_json, run


if TYPE_CHECKING:
    from collections.abc import Iterator


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'tests' / 'fixtures' / 'vision' / 'token_ids.json'
SCRIPT = 'scripts/codegen/vision_token_goldens.py'
RECORDED = ROOT / 'tests' / 'fixtures' / 'pe_text_ids.json'
#: The made-up texts, by kind, and the words and frames of the captions.
CORPUS = Path(__file__).with_name('vision_token_corpus.json')
#: A context no corpus text reaches, so the count of an uncut text can be read.
UNCUT = 8192

_PINNED = re.compile(
    r"snapshot_download\('(?P<repo>[^']+)', revision='(?P<revision>[0-9a-f]{40})'.*?"
    r'allow_patterns=\[(?P<files>[^\]]*)\]'
)


def _long_texts() -> list[str]:
    """Texts around and past the two contexts: each repeated word is one token."""
    out = [' '.join(['dog'] * n) for n in (29, 30, 31, 32, 40, 74, 75, 76, 77, 120)]
    out += [
        ' '.join(['dog'] * 29) + ' dog.',
        'a very long caption ' * 12,
        'antidisestablishmentarianism ' * 20,
        'supercalifragilisticexpialidocious' * 8,
        '1234567890' * 20,
        '!' * 200,
        '赤い車' * 40,
        '😀' * 50,
        'x' * 2000,
        ' ' * 500 + 'a dog after many spaces',
    ]
    return out


def _corpus() -> list[tuple[str, str]]:
    """``(kind, text)`` in a fixed order, each text once."""
    from src.utils.affine import COCO_CLASSES

    corpus = json.loads(CORPUS.read_text('utf-8'))
    frames = corpus['frames']
    lines = [('recorded', c['text']) for c in json.loads(RECORDED.read_text('utf-8'))['cases']]
    lines += [('class_name', name) for name in COCO_CLASSES.values()]
    lines += [
        ('caption', frame.format(subject))
        for index, subject in enumerate(corpus['subjects'])
        for frame in (frames[index % len(frames)], frames[(index + 3) % len(frames)])
    ]
    lines += [(kind, text) for kind, texts in corpus['texts'].items() for text in texts]
    lines += [('long', text) for text in _long_texts()]
    first: dict[str, str] = {}
    for kind, text in lines:
        first.setdefault(text, kind)
    return [(kind, text) for text, kind in first.items()]


def pinned_download() -> tuple[str, str, list[str]]:
    """The repository, revision and file names the image build downloads the tokenizer from."""
    found = _PINNED.search((ROOT / 'Dockerfile').read_text(encoding='utf-8'))
    if found is None:
        msg = 'the Dockerfile no longer downloads the CLIP tokenizer with a pinned revision'
        raise RuntimeError(msg)
    return found['repo'], found['revision'], re.findall(r"'([^']+)'", found['files'])


@contextlib.contextmanager
def _image_tokenizer() -> Iterator[None]:
    """``src/utils/cache.py`` reading a folder with exactly the files of the image build."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from src.utils import cache

    repo, revision, files = pinned_download()

    def fetch(*, local_only: bool) -> Path:
        return Path(
            snapshot_download(
                repo, revision=revision, allow_patterns=files, local_files_only=local_only
            )
        )

    try:
        snapshot = fetch(local_only=True)
    except LocalEntryNotFoundError:
        snapshot = fetch(local_only=False)
    if not all((snapshot / name).is_file() for name in files):
        snapshot = fetch(local_only=False)
    with tempfile.TemporaryDirectory(prefix='clip-tokenizer-') as folder:
        for name in files:
            shutil.copyfile(snapshot / name, Path(folder) / name)
        with mock.patch.object(cache, 'CLIP_TOKENIZER_DIR', Path(folder)):
            cache.get_clip_tokenizer.cache_clear()
            try:
                yield
            finally:
                cache.get_clip_tokenizer.cache_clear()


def clean_without_repair(text: str) -> str:
    """The product's cleaning with ``ftfy``'s repair of a broken encoding switched off: what the
    engine does (``engine/crates/frame_engine/src/front/vision/words/clean.rs``)."""
    import ftfy

    return html.unescape(html.unescape(ftfy.fix_text(text, fix_encoding=False))).strip()


def _cases() -> list[dict[str, Any]]:
    import ftfy

    from src.clients.pe_encoder import PEEncoder
    from src.utils import cache

    lines = _corpus()
    texts = [text for _kind, text in lines]
    pe_rows = PEEncoder()._load_tokenizer()(texts).tolist()
    end = cache.get_clip_tokenizer().eos_token_id

    def count(text: str, *, clean: bool) -> int:
        row = cache.clip_text_tokens(text, UNCUT, clean=clean)[0].tolist()
        # The last end mark: a text may hold the literal mark, and 0 pads but is also a token.
        return int(len(row) - row[::-1].index(end))

    cases = []
    for (kind, text), pe_ids in zip(lines, pe_rows, strict=True):
        cleaned = cache.clean_text(text)
        pe: dict[str, Any] = {
            'ids': pe_ids,
            'token_count': count(text, clean=True),
            'cleaned': cleaned,
        }
        if clean_without_repair(text) != cleaned:
            pe['known_difference'] = True
            steps = ftfy.fix_and_explain(text).explanation or []
            pe['ftfy_steps'] = [step.parameter for step in steps]
        cases.append(
            {
                'kind': kind,
                'text': text,
                'pe': pe,
                'mobileclip': {
                    'ids': cache.clip_text_tokens(text)[0].tolist(),
                    'token_count': count(text, clean=False),
                },
            }
        )
    return cases


def render() -> str:
    """The file's text for the product's tokenizer as it stands."""
    from src.clients.pe_text_backends import PE_TEXT_CONTEXT_LENGTH
    from src.utils.cache import CLIP_CONTEXT_LENGTH

    repo, revision, files = pinned_download()
    with _image_tokenizer():
        cases = _cases()
    document: str = render_json(
        {
            'generated_by': SCRIPT,
            'tokenizer': {'repo': repo, 'revision': revision, 'files': files},
            'towers': {
                'pe': {'context_length': PE_TEXT_CONTEXT_LENGTH, 'clean': True},
                'mobileclip': {'context_length': CLIP_CONTEXT_LENGTH, 'clean': False},
            },
            'cases': cases,
        }
    )
    return document


def main(argv: list[str] | None = None) -> int:
    code: int = run(argv, doc=__doc__, script=Path(__file__), out=OUT, render=render, sandbox=False)
    return code


if __name__ == '__main__':
    sys.exit(main())
