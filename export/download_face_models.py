#!/usr/bin/env python3
"""
Download pre-trained face detection and recognition models.

Models:
- SCRFD-10G-GNKPS: Face detection with 5-point landmarks (~17MB)
- ArcFace w600k_r50: Face recognition ResNet-50 (~166MB)

Sources: InsightFace mirrors on the HuggingFace model hub, each pinned to a commit and checked
against the file's SHA-256 (``hub_pins.py``); a file that does not match is refused.

Usage:
    # From api container:
    docker compose run --rm model-export python /app/export/download_face_models.py

    # Or from host with venv:
    python export/download_face_models.py
"""

import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve

from hub_pins import ChecksumMismatchError, HubFilePin, matches_any, verify_file
from scrfd_constants import DOWNLOAD_PINS as SCRFD_PINS


# =============================================================================
# Model Configuration
# =============================================================================

MODELS: dict[str, dict[str, Any]] = {
    # SCRFD-10G with Batch Normalization and Keypoints
    # Best accuracy/speed trade-off for GPU deployment
    # Note: bnkps = Batch Norm + KeyPoints, gnkps = Group Norm + KeyPoints
    # Using bnkps as it's more widely available
    'scrfd_10g_bnkps': {
        # LPDoctor mirror first, then the Aitrepreneur antelopev2 mirror (same bytes)
        'pins': SCRFD_PINS,
        'filename': 'scrfd_10g_bnkps.onnx',
        'size_mb': 17,
        'description': 'SCRFD face detector with 5-point landmarks (95.2%/93.9%/83.1% WiderFace)',
        'input_shape': '[B, 3, 640, 640]',
        'output': 'boxes, landmarks, scores',
    },
    # ArcFace w600k ResNet-50 (WebFace600K trained)
    # Production-grade face recognition
    'arcface_w600k_r50': {
        'pins': [
            # The file scripts/lib/download.sh fetches and examples/embedding/catalog.tsv records;
            # both downloaders write pytorch_models/arcface_w600k_r50.onnx, so they must agree.
            HubFilePin(
                repo_id='facefusion/models-3.0.0',
                filename='arcface_w600k_r50.onnx',
                revision='728b9659bd9691bf32cbf7f61af478d94b7ba81e',
                sha256='f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1',
                size_bytes=174_388_474,
            ),
            # Fallback: the InsightFace buffalo_l pack's recognition model (a re-export of the same
            # network with other bytes), accepted when an earlier run left it behind
            HubFilePin(
                repo_id='public-data/insightface',
                filename='models/buffalo_l/w600k_r50.onnx',
                revision='33c1063c49c785b7652d3fd529f86fa4f149392b',
                sha256='4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43',
                size_bytes=174_383_860,
            ),
        ],
        'filename': 'arcface_w600k_r50.onnx',
        'size_mb': 166,
        'description': 'ArcFace recognition model (99.8% LFW, 512-dim embeddings)',
        'input_shape': '[B, 3, 112, 112]',
        'output': '512-dim L2-normalized embeddings',
    },
}

# Output directory
OUTPUT_DIR = Path('/app/pytorch_models') if Path('/app').exists() else Path('pytorch_models')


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

        # Download from trusted GitHub releases - url is validated above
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
        inputs = [
            f'{i.name}: {[d.dim_value for d in i.type.tensor_type.shape.dim]}'
            for i in model.graph.input
        ]
        outputs = [
            f'{o.name}: {[d.dim_value for d in o.type.tensor_type.shape.dim]}'
            for o in model.graph.output
        ]
        print(f'  Inputs: {inputs}')
        print(f'  Outputs: {outputs}')

        return True
    except ImportError:
        print('  Warning: onnx not installed, skipping validation')
        return True
    except Exception as e:
        print(f'  Validation failed: {e}')
        return False


def download_model(model_id: str, config: dict, force: bool = False) -> bool:
    """Download a single model."""
    output_path = OUTPUT_DIR / config['filename']

    print(f'\n{"=" * 60}')
    print(f'Model: {model_id}')
    print(f'{"=" * 60}')
    print(f'Description: {config["description"]}')
    print(f'Expected size: ~{config["size_mb"]} MB')
    print(f'Input shape: {config["input_shape"]}')
    print(f'Output: {config["output"]}')
    print(f'Output path: {output_path}')

    # Check if already exists: only the pinned file is reused
    if output_path.exists() and not force:
        if matches_any(output_path, config['pins']):
            print(
                f'  Already exists and is the pinned file: {get_file_size_mb(output_path):.1f} MB'
            )
            if verify_onnx_model(output_path):
                print('  Skipping download (use --force to re-download)')
                return True
            print('  Existing file invalid, re-downloading...')
        else:
            print('  Existing file is not the pinned file, re-downloading...')

    # Try each pinned source
    for i, pin in enumerate(config['pins']):
        print(f'\n  Trying source {i + 1}/{len(config["pins"])}...')
        if not download_with_progress(pin.url, output_path, config['filename']):
            continue
        print(f'  Downloaded: {get_file_size_mb(output_path):.1f} MB')
        try:
            verify_file(output_path, pin)
        except ChecksumMismatchError as exc:
            print(f'  Refused: {exc}')
            output_path.unlink(missing_ok=True)
            continue
        if verify_onnx_model(output_path):
            return True
        print('  Model verification failed, trying next source...')
        output_path.unlink(missing_ok=True)

    print(f'\n  Failed to download {model_id} from all sources')
    return False


def download_all_models(models: list[str] | None = None, force: bool = False) -> dict[str, bool]:
    """Download all specified models."""
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Select models to download
    if models is None:
        models = ['scrfd_10g_bnkps', 'arcface_w600k_r50']

    results = {}
    for model_id in models:
        if model_id not in MODELS:
            print(f'\nUnknown model: {model_id}')
            print(f'Available: {list(MODELS.keys())}')
            results[model_id] = False
            continue

        results[model_id] = download_model(model_id, MODELS[model_id], force)

    return results


# =============================================================================
# Main
# =============================================================================


def print_summary(results: dict[str, bool]) -> int:
    """Print download summary."""
    print('\n' + '=' * 60)
    print('Download Summary')
    print('=' * 60)

    for model_id, success in results.items():
        status = 'OK' if success else 'FAILED'
        filepath = OUTPUT_DIR / MODELS[model_id]['filename']
        size = get_file_size_mb(filepath) if filepath.exists() else 0
        print(f'  {model_id}: {status} ({size:.1f} MB)')

    all_success = all(results.values())
    print()

    if all_success:
        print('All models downloaded successfully!')
        print(f'Output directory: {OUTPUT_DIR}')
        print('\nNext steps:')
        print('  1. Export to TensorRT: python export/export_face_detection.py')
        print('  2. Export to TensorRT: python export/export_face_recognition.py')
    else:
        print('Some downloads failed. Check network and try again.')
        return 1

    return 0


def main() -> int:
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Download face detection and recognition models')
    parser.add_argument(
        '--models',
        nargs='+',
        choices=[*list(MODELS.keys()), 'all'],
        default=None,
        help='Models to download (default: scrfd_10g_bnkps, arcface_w600k_r50)',
    )
    parser.add_argument('--force', action='store_true', help='Re-download even if exists')
    parser.add_argument('--list', action='store_true', help='List available models')
    args = parser.parse_args()

    if args.list:
        print('Available face models:')
        print()
        for model_id, config in MODELS.items():
            print(f'  {model_id}:')
            print(f'    {config["description"]}')
            print(f'    Size: ~{config["size_mb"]} MB')
            print(f'    Input: {config["input_shape"]}')
            print()
        return 0

    # Select models
    models = args.models
    if models and 'all' in models:
        models = list(MODELS.keys())

    print('=' * 60)
    print('Face Model Downloader')
    print('=' * 60)
    print(f'Output directory: {OUTPUT_DIR}')
    print(f'Models: {models or ["scrfd_10g_bnkps", "arcface_w600k_r50"]}')

    results = download_all_models(models, args.force)
    return print_summary(results)


if __name__ == '__main__':
    sys.exit(main())
