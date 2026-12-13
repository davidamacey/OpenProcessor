#!/usr/bin/env python3
"""Served video choice views for the frontend tests.

Writes ``frontend/src/lib/test/fixtures/processingVideoServed.json``: the answers of
``build_video_view`` (``src/services/curation/processing_view_video.py``) for a few choices over two
installed detectors, so the Cropwright tests render the backend's own words and never invent a label,
a preset or a sentence. The file is formatted by prettier after a write (``npx prettier --write``);
``--check`` compares the parsed content, so formatting does not matter and a changed word, preset or
rule fails the check until the file is regenerated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'frontend' / 'src' / 'lib' / 'test' / 'fixtures' / 'processingVideoServed.json'


def render() -> dict[str, object]:
    from src.domain.stage_choice import SWITCHES
    from src.domain.video_choice import VideoFacts, resolve_video_choice
    from src.services.curation.processing_view_video import build_video_view

    facts = VideoFacts(
        default_detector='default_detector',
        detectors={
            'default_detector': ('widget',),
            'yolo11n': ('person', 'chair', 'bottle', 'cup'),
        },
        not_detect=frozenset(),
        pose_installed=False,
        segmenter_configured=False,
    )

    def view(*, faces_allowed: bool = True, photo: Any = None, **choice: Any) -> dict[str, object]:
        allowed = SWITCHES if faces_allowed else SWITCHES - {'faces'}
        resolved = resolve_video_choice(allowed=allowed, facts=facts, **choice)
        served = build_video_view(
            resolved,
            facts,
            revision=5,
            allowed=allowed,
            faces_off_sentence=None,
            photo_stages=photo,
        )
        return served.model_dump(mode='json')

    return {
        'full': view(preset='full'),
        'find_in_videos': view(preset='find_in_videos'),
        'faces_off_not_followed': view(
            preset='full', faces_allowed=False, photo=frozenset({'detect'})
        ),
        'custom_detector_classes': view(
            stages=['detect', 'ocr'], detector='yolo11n', classes=['chair'], sample_every_s=2.0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='fail if the fixture is stale')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    served = render()
    if args.check:
        if not OUT.exists() or json.loads(OUT.read_text(encoding='utf-8')) != served:
            sys.stderr.write(
                f'{OUT.relative_to(ROOT)} is stale: run scripts/codegen/video_choice_fixture.py '
                'then npx prettier --write on it\n'
            )
            return 1
        return 0
    OUT.write_text(json.dumps(served, indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
