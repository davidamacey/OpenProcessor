#!/usr/bin/env python3
"""
PE-Core Checkpoint Download + Verification
==========================================

Fetches the Perception Encoder (PE-Core) checkpoint both PE converters load:

* ``export/weights/pe.py`` — vision tower -> ``pe_image_encoder``
* ``export/weights/pe_text.py``  — text tower   -> ``pe_text_encoder``

and, at runtime, the in-process PyTorch fallback of
``src/clients/pe_encoder.py`` (``PEEncoder.warm_text_encoder``), which goes
through ``perception_models``' own ``hf_hub_download`` call and so reads the
same HuggingFace cache this script populates.

Source
------
``facebook/PE-Core-L14-336`` on the HuggingFace Hub, file
``PE-Core-L14-336.pt`` (~2.7 GB, both towers in one state dict). The repo is
**not gated** (Apache-2.0) — no ``huggingface-cli login`` needed. The
HF-native repackaging ``facebook/PE-Core-L14-336-hf`` (only used by the image
exporter's ``--method optimum``) *is* gated; that path needs the token in ``secrets/huggingface/token`` (``HF_TOKEN_PATH`` names it in the export container).

Pinning
-------
The download is pinned to an exact repo commit and the file is checked
against its SHA-256 (the Hub's LFS object id, which is also the blob name in
the local HF cache), so a silently re-uploaded checkpoint cannot change the
embedding space under an existing index. The light variants (PE-Core-B16-224,
S16-384, T16-384) are pinned the same way; any other PE variant has no pin on
record and downloads from ``main`` with a warning and no checksum.

Where it lands
--------------
The standard HF cache (``$HF_HUB_CACHE`` / ``$HF_HOME/hub``, default
``~/.cache/huggingface/hub``). In the API container that is
``/home/appuser/.cache/huggingface`` — bind-mounted from
``./cache/huggingface`` by docker-compose.yml — so one download serves the
exporters and the API.

Usage
-----
    # In the API container (recommended; the cache is mounted there)
    docker compose run --rm model-export python /app/export/download_pe_weights.py

    # Anywhere with huggingface_hub installed; print only the resolved path
    python export/download_pe_weights.py --print-path

    # Verify an already-downloaded / hand-copied checkpoint (offline)
    python export/download_pe_weights.py --verify-file /path/to/PE-Core-L14-336.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from hub_pins import ChecksumMismatchError, HubFilePin, verify_file


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


DEFAULT_VARIANT = 'PE-Core-L14-336'


# Recorded from the Hub API (``/api/models/facebook/PE-Core-L14-336``) and the
# file's ``X-Linked-ETag`` header, which is the LFS SHA-256.
PINS: dict[str, HubFilePin] = {
    'PE-Core-L14-336': HubFilePin(
        repo_id='facebook/PE-Core-L14-336',
        filename='PE-Core-L14-336.pt',
        revision='bafb0f76541d399057e980a25947f67acec76575',
        sha256='0cdab5b338cbaa1e7a5dcd1b2fb4c9f4d5df1abd289564658edbab64a650e7e8',
        size_bytes=2_684_747_432,
    ),
    # The light variants (Apache-2.0, not gated; model cards read 12 Dec 2026): each repo's head commit and
    # the file's LFS SHA-256 (X-Linked-ETag), sizes from the Hub tree API.
    'PE-Core-B16-224': HubFilePin(
        repo_id='facebook/PE-Core-B16-224',
        filename='PE-Core-B16-224.pt',
        revision='a16450b46fef32363459920c2685a1b4ef13dcd9',
        sha256='0a5c220aa083488e0fc9221f766dced8a576b7074662d9b9da923da1e8844fce',
        size_bytes=1_790_786_632,
    ),
    'PE-Core-S16-384': HubFilePin(
        repo_id='facebook/PE-Core-S16-384',
        filename='PE-Core-S16-384.pt',
        revision='aabf3b990573d8114ae6e501b4697106beac8f19',
        sha256='ccc8340a14ea3ebf557a288ba4ed4a5bc026ab98bb4da42fc745d44b4c5c5ffb',
        size_bytes=348_852_712,
    ),
    'PE-Core-T16-384': HubFilePin(
        repo_id='facebook/PE-Core-T16-384',
        filename='PE-Core-T16-384.pt',
        revision='8b4722741a516c18e7d311f158f13c600fea6c78',
        sha256='868f89f066b7c1ae51add02d2cb7b925fd051076282773f2ec3c71359fbdaf3b',
        size_bytes=278_284_008,
    ),
}


def pin_for(variant: str) -> HubFilePin:
    """The pin for ``variant``, or an unpinned ``main`` reference.

    The unpinned fallback follows ``perception_models``' own naming
    convention (``hf://facebook/<name>:<name>.pt``).
    """
    if variant in PINS:
        return PINS[variant]
    return HubFilePin(
        repo_id=f'facebook/{variant}', filename=f'{variant}.pt', revision=None, sha256=None
    )


def download_checkpoint(
    variant: str = DEFAULT_VARIANT,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
    verify: bool = True,
) -> Path:
    """Download (or reuse from cache) the PE checkpoint and return its path.

    Args:
        variant: PE checkpoint name, e.g. ``PE-Core-L14-336``.
        revision: Override the pinned repo commit. Overriding also disables
            the checksum, which only describes the pinned revision.
        cache_dir: HF cache root override (default: the HF env defaults).
        verify: Check the pinned SHA-256 after download.
    """
    from huggingface_hub import hf_hub_download

    pin = pin_for(variant)
    if revision is not None and revision != pin.revision:
        pin = HubFilePin(pin.repo_id, pin.filename, revision, None)
    if pin.revision is None:
        logger.warning(f'{variant} has no pinned revision; downloading from main.')

    logger.info(f'Resolving {pin.repo_id}:{pin.filename} @ {pin.revision or "main"}')
    path = Path(
        hf_hub_download(
            repo_id=pin.repo_id,
            filename=pin.filename,
            revision=pin.revision,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    )
    logger.info(f'  -> {path}')
    if verify:
        verify_file(path, pin)
    return path


def resolve_checkpoint(
    variant: str = DEFAULT_VARIANT,
    checkpoint_path: Path | None = None,
    *,
    verify: bool = True,
) -> Path:
    """The checkpoint an exporter should load.

    An explicit ``checkpoint_path`` (a hand-copied / air-gapped file) wins
    and is verified against the pin when the variant has one; otherwise the
    pinned revision is downloaded into (or found in) the HF cache.
    """
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f'--checkpoint-path {path} does not exist')
        if verify:
            verify_file(path, pin_for(variant))
        return path
    return download_checkpoint(variant, verify=verify)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Download + verify the PE-Core checkpoint used by both PE exporters',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--variant', default=DEFAULT_VARIANT, help=f'default: {DEFAULT_VARIANT}')
    parser.add_argument(
        '--revision', default=None, help='Override the pinned HF commit (disables the checksum)'
    )
    parser.add_argument('--cache-dir', type=Path, default=None, help='HF cache root override')
    parser.add_argument('--no-verify', action='store_true', help='Skip the SHA-256 check')
    parser.add_argument(
        '--verify-file',
        type=Path,
        default=None,
        help='Verify an existing checkpoint file against the pin and exit (no network)',
    )
    parser.add_argument(
        '--print-path', action='store_true', help='Print only the resolved path on stdout'
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_path:
        logging.getLogger().setLevel(logging.WARNING)
    try:
        if args.verify_file is not None:
            verify_file(args.verify_file, pin_for(args.variant))
            path = args.verify_file
        else:
            path = download_checkpoint(
                args.variant,
                revision=args.revision,
                cache_dir=args.cache_dir,
                verify=not args.no_verify,
            )
    except (ChecksumMismatchError, FileNotFoundError) as exc:
        logger.error(str(exc))
        return 1
    print(path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
