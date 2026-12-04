#!/usr/bin/env python3
"""
Download PP-OCRv6 models for text detection and recognition.

Models:
- PP-OCRv6 medium detection: ~62MB
- PP-OCRv6 medium recognition: ~77MB (and its inference.yml, which carries the character dictionary)

Sources:
- PaddlePaddle ONNX repos on Hugging Face (PP-OCRv6_medium_det_onnx, PP-OCRv6_medium_rec_onnx), each
  pinned to a commit and checked against the file's SHA-256 (``hub_pins.py``)

Usage:
    # From api container:
    docker compose run --rm model-export python /app/export/download_paddleocr.py

    # Or from host with venv:
    python export/download_paddleocr.py
"""

import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve

from hub_pins import ChecksumMismatchError, HubFilePin, matches_any, verify_file


# =============================================================================
# Model Configuration
# =============================================================================

# PP-OCRv6 medium tier (docs/research/copy_text_ocr_v2_results.md: +0.044 lines on 400 public photos).
# Source: the official PaddlePaddle ONNX repos on Hugging Face (Apache-2.0), exported by
# PaddleOCR itself; no third-party repackaging.
# https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx
# https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx
REC_CONFIG_FILENAME = 'ppocrv6_rec_medium.inference.yml'

MODELS: dict[str, dict[str, Any]] = {
    # Input: [B, 3, H, W], dynamic H and W. Output: text probability map.
    'ppocrv6_det_medium': {
        'pins': [
            HubFilePin(
                repo_id='PaddlePaddle/PP-OCRv6_medium_det_onnx',
                filename='inference.onnx',
                revision='61323801669c338b7891481ec7bac61ce31b576a',
                sha256='eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1',
                size_bytes=62_032_837,
            ),
        ],
        'filename': 'ppocrv6_det_medium.onnx',
        'size_mb': 62,
        'description': 'PP-OCRv6 medium text detector',
        'input_shape': '[B, 3, H, W] (dynamic)',
        'output': 'probability map for text regions',
        'preprocessing': '(x / 255 - mean) / std, ImageNet mean/std, BGR array order',
    },
    # Input: [B, 3, 48, W], dynamic W. Output: [B, T, 18710] (18708 dictionary + blank + space).
    'ppocrv6_rec_medium': {
        'pins': [
            HubFilePin(
                repo_id='PaddlePaddle/PP-OCRv6_medium_rec_onnx',
                filename='inference.onnx',
                revision='50c7eacafc52fa7bcf4194e8cd08e46f8558504b',
                sha256='9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba',
                size_bytes=76_554_979,
            ),
        ],
        'filename': 'ppocrv6_rec_medium.onnx',
        'size_mb': 77,
        'description': 'PP-OCRv6 medium text recognizer (CTC)',
        'input_shape': '[B, 3, 48, W] (dynamic W)',
        'output': 'character sequence probabilities',
        'preprocessing': '(x / 255 - 0.5) / 0.5 = x / 127.5 - 1, BGR',
    },
    # The recogniser's own character_dict. export_paddleocr_rec.py refuses to build when it differs from
    # the committed dictionary, so a model repo that changes its characters cannot ship unnoticed.
    'ppocrv6_rec_medium_config': {
        'pins': [
            HubFilePin(
                repo_id='PaddlePaddle/PP-OCRv6_medium_rec_onnx',
                filename='inference.yml',
                revision='50c7eacafc52fa7bcf4194e8cd08e46f8558504b',
                sha256='991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129',
                size_bytes=150_580,
            ),
        ],
        'filename': REC_CONFIG_FILENAME,
        'size_mb': 1,
        'description': 'PP-OCRv6 medium recognizer inference.yml (character_dict)',
        'is_onnx': False,
    },
}

# The PP-OCRv6 dictionary (ppocrv6_dict.txt, 18708 chars) is committed to git in
# models/paddleocr_rec_trt_uint8/; only the ONNX models are downloaded.

# Output directory
OUTPUT_DIR = (
    Path('/app/pytorch_models/paddleocr')
    if Path('/app').exists()
    else Path('pytorch_models/paddleocr')
)


# =============================================================================
# Download Functions
# =============================================================================


def get_file_size_mb(filepath: Path) -> float:
    """Get file size in MB."""
    if filepath.exists():
        return filepath.stat().st_size / (1024 * 1024)
    return 0


def download_with_progress(url: str, output_path: Path, desc: str = '') -> bool:
    """Download file with progress indicator."""
    print(f'  Downloading from: {url[:80]}...')

    try:
        start_time = time.time()

        def progress_hook(block_count: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                downloaded = block_count * block_size
                percent = min(100, downloaded * 100 / total_size)
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                elapsed = time.time() - start_time
                speed = mb_downloaded / elapsed if elapsed > 0 else 0
                print(
                    f'\r  Progress: {percent:5.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB) '
                    f'@ {speed:.1f} MB/s',
                    end='',
                    flush=True,
                )

        # Download from trusted GitHub/Gitee releases - url is validated above
        urlretrieve(url, output_path, reporthook=progress_hook)  # nosec B310  URL comes from the hardcoded model source list
        print()  # New line after progress
        return True

    except (URLError, HTTPError) as e:
        print(f'\n  Failed: {e}')
        return False
    except Exception as e:
        print(f'\n  Error: {e}')
        return False


def verify_onnx_model(filepath: Path) -> bool:
    """Verify ONNX model is valid."""
    try:
        import onnx

        model = onnx.load(str(filepath))
        onnx.checker.check_model(model)
        print(f'  Model valid: {len(model.graph.node)} nodes')

        # Print input/output info
        inputs = []
        for i in model.graph.input:
            dims = [
                d.dim_value if d.dim_value else d.dim_param for d in i.type.tensor_type.shape.dim
            ]
            inputs.append(f'{i.name}: {dims}')

        outputs = []
        for o in model.graph.output:
            dims = [
                d.dim_value if d.dim_value else d.dim_param for d in o.type.tensor_type.shape.dim
            ]
            outputs.append(f'{o.name}: {dims}')

        print(f'  Inputs: {inputs}')
        print(f'  Outputs: {outputs}')

        return True
    except ImportError:
        print('  Warning: onnx not installed, skipping validation')
        return True
    except Exception as e:
        print(f'  Validation failed: {e}')
        return False


def _print_model_banner(model_id: str, config: dict, output_path: Path) -> None:
    print(f'\n{"=" * 60}')
    print(f'Model: {model_id}')
    print(f'{"=" * 60}')
    print(f'Description: {config["description"]}')
    if 'size_mb' in config:
        print(f'Expected size: ~{config["size_mb"]} MB')
    if 'input_shape' in config:
        print(f'Input shape: {config["input_shape"]}')
    if 'output' in config:
        print(f'Output: {config["output"]}')
    print(f'Output path: {output_path}')


def _existing_file_is_usable(output_path: Path, config: dict) -> bool:
    """True when a previously downloaded file is the pinned file and a valid ONNX graph."""
    if not matches_any(output_path, config['pins']):
        print('  Existing file is not the pinned file, re-downloading...')
        return False
    print(f'  Already exists and is the pinned file: {get_file_size_mb(output_path):.2f} MB')
    if not config.get('is_onnx', True) or verify_onnx_model(output_path):
        print('  Skipping download (use --force to re-download)')
        return True
    return False


def _fetch_from_source(pin: HubFilePin, output_path: Path, config: dict) -> bool:
    """Download one pinned source and validate it; False means try the next source."""
    if not download_with_progress(pin.url, output_path, config['filename']):
        return False
    print(f'  Downloaded: {get_file_size_mb(output_path):.2f} MB')
    try:
        verify_file(output_path, pin)
    except ChecksumMismatchError as exc:
        print(f'  Refused: {exc}')
        output_path.unlink(missing_ok=True)
        return False
    if not config.get('is_onnx', True) or verify_onnx_model(output_path):
        return True
    print('  Model verification failed, trying next source...')
    output_path.unlink(missing_ok=True)
    return False


def download_model(model_id: str, config: dict, force: bool = False) -> bool:
    """Download a single model."""
    output_path = OUTPUT_DIR / config['filename']
    _print_model_banner(model_id, config, output_path)

    if output_path.exists() and not force and _existing_file_is_usable(output_path, config):
        return True

    for i, pin in enumerate(config['pins']):
        print(f'\n  Trying source {i + 1}/{len(config["pins"])}...')
        if _fetch_from_source(pin, output_path, config):
            return True

    print(f'\n  Failed to download {model_id} from all sources')
    return False


def download_all(force: bool = False) -> dict[str, bool]:
    """Download all models."""
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    # Download models
    for model_id, config in MODELS.items():
        results[model_id] = download_model(model_id, config, force)

    return results


# =============================================================================
# Main
# =============================================================================


def print_summary(results: dict[str, bool]) -> int:
    """Print download summary."""
    print('\n' + '=' * 60)
    print('Download Summary')
    print('=' * 60)

    for item_id, success in results.items():
        status = 'OK' if success else 'FAILED'

        config = MODELS.get(item_id)
        if config:
            filepath = OUTPUT_DIR / config['filename']
            size = get_file_size_mb(filepath) if filepath.exists() else 0
            print(f'  {item_id}: {status} ({size:.2f} MB)')
        else:
            print(f'  {item_id}: {status}')

    all_success = all(results.values())
    print()

    if all_success:
        print('All downloads completed successfully!')
        print(f'Output directory: {OUTPUT_DIR}')
        print('\nFiles:')
        for f in OUTPUT_DIR.iterdir():
            print(f'  - {f.name} ({get_file_size_mb(f):.2f} MB)')
        print('\nNext steps:')
        print('  1. Export detection to TRT: python export/export_paddleocr_det.py')
        print('  2. Export recognition to TRT: python export/export_paddleocr_rec.py')
        return 0
    print('Some downloads failed. Check network and try again.')
    return 1


def main() -> int:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Download PP-OCRv6 models')
    parser.add_argument('--force', action='store_true', help='Re-download even if exists')
    parser.add_argument('--list', action='store_true', help='List available models')
    args = parser.parse_args()

    if args.list:
        print('Available PP-OCRv6 models:')
        print()
        for model_id, config in MODELS.items():
            print(f'  {model_id}:')
            print(f'    {config["description"]}')
            print(f'    Size: ~{config["size_mb"]} MB')
            if 'input_shape' in config:
                print(f'    Input: {config["input_shape"]}')
            print()
        print('Note: Multilingual dictionary (ppocrv6_dict.txt) is committed to git.')
        return 0

    print('=' * 60)
    print('PP-OCRv6 Model Downloader')
    print('=' * 60)
    print(f'Output directory: {OUTPUT_DIR}')
    print()
    print('Models to download:')
    print('  - PP-OCRv6 medium Detection (text region detection)')
    print('  - PP-OCRv6 medium Recognition (text reading) and its inference.yml')
    print('  (Dictionary is committed to git, no download needed)')

    results = download_all(args.force)
    return print_summary(results)


if __name__ == '__main__':
    sys.exit(main())
