"""The PE text tower is fed by the torch-free CLIP tokenizer, id for id the one PE ships.

``tests/fixtures/pe_text_ids.json`` was recorded once from ``SimpleTokenizer(context_length=32)`` of
``perception_models`` at the commit the Dockerfile pins (that module imports torch). The API image
carries no torch, so ``PEEncoder`` tokenizes with the Transformers ``CLIPTokenizer`` of
``src/utils/cache.py`` (the tokenizer files of ``openai/clip-vit-base-patch32`` at the revision the
Dockerfile downloads; the test fetches the same pinned files once into the Hugging Face cache, they are
not kept in the tree) plus PE's text cleaning. The
corpus covers plain and mixed case, whitespace, contractions, digits, punctuation, curly quotes,
full-width and ligature letters, decomposed accents, mojibake, escaped entities, emoji, CJK, Arabic,
the empty string and text longer than the context.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from huggingface_hub import snapshot_download

from src.clients.pe_encoder import PEEncoder
from src.utils import cache


if TYPE_CHECKING:
    from collections.abc import Iterator


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'tests' / 'fixtures'
RECORDED = json.loads((FIXTURES / 'pe_text_ids.json').read_text())
CASES = RECORDED['cases']


@pytest.fixture(scope='session')
def tokenizer_dir() -> Path:
    """The tokenizer files the image build downloads: repo and revision are read from the Dockerfile."""
    download = re.search(
        r"snapshot_download\('(?P<repo>[^']+)', revision='(?P<revision>[0-9a-f]{40})'",
        (ROOT / 'Dockerfile').read_text(),
    )
    assert download, 'the Dockerfile no longer downloads the CLIP tokenizer with a pinned revision'
    return Path(
        snapshot_download(
            download['repo'],
            revision=download['revision'],
            allow_patterns=[
                'vocab.json',
                'merges.txt',
                'tokenizer_config.json',
                'special_tokens_map.json',
            ],
        )
    )


@pytest.fixture
def clip_tokenizer(monkeypatch: pytest.MonkeyPatch, tokenizer_dir: Path) -> Iterator[None]:
    monkeypatch.setattr(cache, 'CLIP_TOKENIZER_DIR', tokenizer_dir)
    cache.get_clip_tokenizer.cache_clear()
    yield
    cache.get_clip_tokenizer.cache_clear()


@pytest.mark.usefixtures('clip_tokenizer')
def test_the_tokenizer_gives_the_recorded_ids_for_the_whole_corpus() -> None:
    tokenize = PEEncoder()._load_tokenizer()

    ids = np.asarray(tokenize([case['text'] for case in CASES]))

    assert ids.shape == (len(CASES), RECORDED['context_length'])
    wrong = [
        case['text'] for case, row in zip(CASES, ids.tolist(), strict=True) if row != case['ids']
    ]
    assert not wrong, f'ids differ from the recorded PE ids for: {wrong}'


@pytest.mark.usefixtures('clip_tokenizer')
def test_a_text_longer_than_the_context_ends_with_the_end_token() -> None:
    tokenize = PEEncoder()._load_tokenizer()

    row = np.asarray(tokenize(['x ' * 60]))[0]

    assert row[0] == 49406
    assert row[-1] == 49407


def test_the_tokenizer_runs_with_torch_blocked(tokenizer_dir: Path) -> None:
    code = f"""
import json, sys
sys.modules['torch'] = None
from pathlib import Path
from src.utils import cache
import src.clients.pe_encoder as pe
cache.CLIP_TOKENIZER_DIR = Path({str(tokenizer_dir)!r})
recorded = json.loads(Path({str(FIXTURES / 'pe_text_ids.json')!r}).read_text())
tokenize = pe.PEEncoder()._load_tokenizer()
ids = tokenize([c['text'] for c in recorded['cases']]).tolist()
wrong = [c['text'] for c, row in zip(recorded['cases'], ids) if row != c['ids']]
assert not wrong, wrong
assert 'core.vision_encoder.tokenizer' not in sys.modules
loaded = sorted(m for m, v in sys.modules.items() if v is not None and m.split('.')[0] in ('torch', 'core'))
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
