"""Write the plan files the photo rows send, from the API's own plan builder, with a project bound.

    .venv/bin/python scripts/bench/engine_speed/make_plans.py OUT_DIR

The full plans are ``ingest_engine_plan`` of a workspace or a library project; the ``only_*`` plans keep one
branch of the library's full plan, and ``library_full_no_ocr`` is that plan without text. The single-task
plans of the other models (``only_pose``, ``detect_pose``, ``only_detect_yolo11``, ``two_detectors``,
``only_plate_reader``) put those models in the place of the full plan's.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

if TYPE_CHECKING:
    from src.config.projects import ProjectKind
    from src.domain.processing_choice import PresetName

DETECTOR = 'yolo26_small_trt'
# The other models of the single-task plans; engine_up.sh preloads them.
POSE_MODEL = 'yolo26_small_pose'
YOLO11_DETECTOR = 'yolov11_small_trt_end2end'


def build_plan(kind: ProjectKind, preset: PresetName) -> Any:
    """The engine plan the API sends for a ``kind`` project with the ``preset`` processing choice."""
    from src.config.project_context import set_bound_project
    from src.config.projects import ProjectRecord
    from src.domain.processing_choice import resolve_choice
    from src.domain.stage_choice import SWITCHES
    from src.domain.suppression import TOPK_DEFAULT_CONF, SuppressionSettings
    from src.services.core_encoder import encoder_of
    from src.services.curation.ingest_gpu_decode import ingest_engine_plan
    from src.services.curation.ingest_recipe import curation_recipe

    # only ``kind`` is read by the plan builder (``is_library``)
    set_bound_project(cast('ProjectRecord', SimpleNamespace(kind=kind, slug='bench')))
    service = SimpleNamespace(
        profile=SimpleNamespace(
            detector_model=DETECTOR, input_size=640, letterbox_fill=(114, 114, 114)
        ),
        policy=SimpleNamespace(
            embedding=SimpleNamespace(mode='all', classes=None),
            detect=SimpleNamespace(classes=None, exclude_classes=()),
        ),
        later_profiles=(),
        # what the product sends for a top-k head with no stored settings (src/services/models/suppression.py)
        suppression={DETECTOR: SuppressionSettings(conf=TOPK_DEFAULT_CONF)},
        recipe=curation_recipe(
            encoder_of('pe') if kind == 'library' else None,
            resolve_choice(kind, preset=preset, allowed=SWITCHES),
        ),
    )
    return ingest_engine_plan(cast('Any', service), library=kind == 'library')


def one_branch_plans(full: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The plans cut out of the library's full plan: one branch or one task each, and the plan without text.

    An empty plan is refused by the engine, so decode alone is measured with ``only_signals``.
    """

    def single(branches: list[str], keep: list[str], crops: str = 'none') -> dict[str, Any]:
        doc = {key: full[key] for key in keep if key in full}
        doc.update(branches=branches, crops=crops, version=full['version'])
        return doc

    from src.services.engine_inference import LINE_READER_MODEL, line_reader_spec

    detector = full['detector']
    yolo11 = {**detector, 'model': YOLO11_DETECTOR}
    pose = {**detector, 'model': POSE_MODEL}
    # one line of the whole photo read as a plate: it measures time, not reading
    plate_text = {
        **full['ocr'],
        'max_lines': 1,
        'line_reader': dataclasses.asdict(line_reader_spec(LINE_READER_MODEL)),
    }
    no_ocr = {key: value for key, value in full.items() if key != 'ocr'}
    no_ocr['branches'] = [branch for branch in full['branches'] if branch != 'ocr']

    return {
        'only_detect': single(['detect'], ['detector']),
        'only_embed_frame': single(['embed_frame'], ['embed']),
        'only_faces': single(['faces', 'face_embed'], ['faces']),
        'only_faces_expressions': single(
            ['faces', 'face_embed', 'expressions'], ['faces', 'expressions']
        ),
        'only_ocr': single(['ocr'], ['ocr']),
        'only_signals': single(['signals'], ['signals']),
        'only_detect_crops': single(
            ['detect', 'embed_crops'],
            ['detector', 'crop_embed', 'embed_classes'],
            full.get('crops', 'inline'),
        ),
        'only_pose': single(['pose'], []) | {'pose': pose},
        'detect_pose': single(['detect', 'pose'], ['detector']) | {'pose': pose},
        'only_detect_yolo11': single(['detect'], []) | {'detector': yolo11},
        'two_detectors': single(['detect'], ['detector']) | {'more_detectors': [yolo11]},
        'only_plate_reader': single(['ocr'], []) | {'ocr': plate_text},
        'library_full_no_ocr': no_ocr,
    }


def write_plans(out: Path) -> None:
    """Write every plan of the photo rows into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    workspace = build_plan('workspace', 'full')
    (out / 'workspace_full.json').write_text(str(workspace.to_json()))
    frame = dataclasses.replace(
        workspace,
        branches=('detect', 'embed_frame'),
        crop_embed=None,
        embed_classes=None,
        crops='none',
    )
    (out / 'frame.json').write_text(str(frame.to_json()))
    presets: tuple[PresetName, ...] = ('full', 'photo_library')
    for preset in presets:
        (out / f'library_{preset}.json').write_text(str(build_plan('library', preset).to_json()))
    library_full = json.loads((out / 'library_full.json').read_text())
    for name, doc in one_branch_plans(library_full).items():
        (out / f'{name}.json').write_text(json.dumps(doc, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('out_dir', type=Path, help='the folder the plan files go to')
    write_plans(parser.parse_args(argv).out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
