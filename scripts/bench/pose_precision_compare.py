#!/usr/bin/env python3
"""COCO key-point average precision of a pose model's answers captured through the engine, FP16 against FP32.

    pose_precision_compare.py capture --root val2017 --annotations person_keypoints_val2017.json \\
        --url HOST:PORT --metrics-url http://HOST:PORT/metrics --plan only_pose.json --out fp32.jsonl
    pose_precision_compare.py compare --annotations person_keypoints_val2017.json \\
        --fp32 fp32.jsonl --fp16 fp16.jsonl [--out result.json]

``capture`` is one arm: it sends every photo of the annotations (or of ``--list``) to one engine with the pose plan
of ``engine_speed/make_plans.py`` and saves each person's key points, with the plan, the executor and the precision
the engine's own metrics page reports for the pose model. The engine is started once per arm, the FP32 one with
``OP_FRAME_ENGINE_YOLO_PRECISION=fp32``. The suppression threshold is lowered to the one Ultralytics validates at,
since an average precision needs the unsure detections too.

``compare`` scores both arms with pycocotools' ``COCOeval(iouType='keypoints')`` (object key-point similarity,
``pycocotools/cocoeval.py`` ``computeOks``) and holds FP16 to ``--bar`` of FP32's AP. It
refuses two arms that differ in anything but the precision. Exit 0 the bar is kept, 1 it is not, 2 the arms cannot
be judged. ``capture`` exits 1 when a photo was not answered.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from prometheus_client.parser import text_string_to_metric_families
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.clients import frame_engine as fe
from src.clients.model_pool import AsyncModelPool
from src.domain import frame_engine_outputs as out, frame_engine_wire as wire
from src.domain.suppression import SuppressionSettings


#: The one category of the COCO person key-point annotations.
PERSON = 1
#: Ultralytics' validation threshold (``ultralytics/engine/validator.py``).
CONF = 0.001
BAR = 0.99
#: The series of the engine's metrics page that names each loaded model's executor and precision.
PLACED = 'op_frame_engine_model_accuracy_ratio'
ARMS = ('fp32', 'fp16')


class RefusedError(Exception):
    """The run or the two arms cannot be judged."""


def read_page(url: str) -> str:
    """The engine's metrics page.

    Raises:
        RefusedError: It cannot be read.
    """
    try:
        return httpx.get(url, timeout=30).raise_for_status().text
    except httpx.HTTPError as exc:
        raise RefusedError(f'the metrics page {url} cannot be read: {exc}') from exc


def placed(page: str, model: str) -> tuple[str, str]:
    """``(executor, precision)`` the engine reports for ``model``.

    Raises:
        RefusedError: The page does not show the model, or shows it twice over.
    """
    found = {
        (sample.labels.get('executor', ''), sample.labels.get('precision', ''))
        for family in text_string_to_metric_families(page)
        for sample in family.samples
        if sample.name == PLACED and sample.labels.get('model') == model
    }
    if len(found) != 1:
        raise RefusedError(
            f'the metrics page does not show where {model} is placed: {PLACED} has {sorted(found)}'
        )
    return next(iter(found))


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def photos_of(annotations: Path, names: Path | None) -> list[dict[str, Any]]:
    """The annotated photos (``id``, ``file_name``, ``width``, ``height``), or those ``names`` lists by file name."""
    images = json.loads(annotations.read_text(encoding='utf-8'))['images']
    if names is None:
        return list(images)
    by_name = {image['file_name']: image for image in images}
    wanted = [line.strip() for line in names.read_text().splitlines() if line.strip()]
    if unknown := [name for name in wanted if name not in by_name]:
        raise RefusedError(
            f'{len(unknown)} listed photos are not in the annotations, first {unknown[0]}'
        )
    return [by_name[name] for name in wanted]


def pose_plan(path: Path, conf: float) -> wire.EnginePlan:
    """The pose plan of ``path`` with its suppression threshold set to ``conf``."""
    plan = wire.parse_plan(path.read_text(), has_boxes=False)
    if plan.pose is None:
        raise RefusedError(f'{path} has no pose task')
    suppression = SuppressionSettings(conf=conf).over(plan.pose.suppression)
    return dataclasses.replace(plan, pose=dataclasses.replace(plan.pose, suppression=suppression))


def row_of(image: dict[str, Any], answer: fe.EngineAnswer) -> dict[str, Any]:
    """One photo's line of an arm: whether it was answered and each person's score and normalized key points."""
    row: dict[str, Any] = {'image_id': image['id'], 'file': image['file_name'], 'ok': answer.ok}
    if not answer.ok:
        row['error'] = f'{answer.status}; {answer.branches}'
        return row
    width, height = (int(v) for v in answer.outputs[out.SIZE])
    if (width, height) != (image['width'], image['height']):
        row['ok'] = False
        row['error'] = (
            f'the engine saw {width}x{height}, the annotations say {image["width"]}x{image["height"]}'
        )
        return row
    row['people'] = [
        {'score': float(score), 'keypoints': [float(v) for v in keypoints]}
        for score, keypoints in zip(
            answer.outputs[out.POSE_SCORES], answer.outputs[out.POSE_KEYPOINTS], strict=True
        )
    ]
    return row


async def send(
    args: argparse.Namespace, plan: wire.EnginePlan, images: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    pool = AsyncModelPool(
        url=args.url,
        pool_size=args.in_flight,
        max_concurrent=args.in_flight,
        channel_options=fe.ENGINE_CHANNEL_OPTIONS,
    )
    await pool.initialize()
    slots = asyncio.Semaphore(args.in_flight)

    async def one(image: dict[str, Any]) -> dict[str, Any]:
        async with slots:
            data = await asyncio.to_thread((args.root / image['file_name']).read_bytes)
            try:
                answer = await fe.process(pool, data, plan)
            except fe.EngineCallError as exc:
                return {
                    'image_id': image['id'],
                    'file': image['file_name'],
                    'ok': False,
                    'error': f'call_error:{exc.code} {str(exc)[:300]}',
                }
        return row_of(image, answer)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(image)) for image in images]
    finally:
        await pool.close()
    return [task.result() for task in tasks]


def capture(args: argparse.Namespace) -> int:
    plan = pose_plan(args.plan, args.conf)
    assert plan.pose is not None  # pose_plan refused otherwise
    images = photos_of(args.annotations, args.list)
    rows = asyncio.run(send(args, plan, images))
    # read after the photos: a model that was not preloaded is loaded by the first of them
    executor, precision = placed(read_page(args.metrics_url), plan.pose.model)
    header = {
        'plan': json.loads(plan.to_json()),
        'pose_model': plan.pose.model,
        'conf': args.conf,
        'executor': executor,
        'precision': precision,
        'annotations_sha256': _digest(args.annotations),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(line) + '\n' for line in (header, *rows)))
    failed = [row for row in rows if not row['ok']]
    print(
        f'{args.out.name}: {plan.pose.model} on {executor} at {precision}, photos {len(rows)}, '
        f'not ok {len(failed)}'
    )
    for row in failed[:5]:
        print(f'  {row["file"]}: {row["error"]}')
    return 1 if failed else 0


def read_arm(path: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """An arm's header and its rows by photo id."""
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    header, rows = lines[0], lines[1:]
    by_id = {row['image_id']: row for row in rows}
    if len(by_id) != len(rows):
        raise RefusedError(f'{path}: a photo is there twice')
    return header, by_id


def judged_arms(args: argparse.Namespace) -> dict[str, tuple[dict[str, Any], dict[int, Any]]]:
    """Both arms, refused unless they differ in the precision only and every photo was answered."""
    arms = {name: read_arm(getattr(args, name)) for name in ARMS}
    digest = _digest(args.annotations)
    for name, (header, rows) in arms.items():
        if header['annotations_sha256'] != digest:
            raise RefusedError(f'the {name} arm was captured against another annotations file')
        if header['precision'] != name:
            raise RefusedError(f'the {name} arm ran at {header["precision"]}')
        for row in rows.values():
            if not row['ok']:
                raise RefusedError(
                    f'{row["file"]} of the {name} arm was not answered: {row["error"]}'
                )
    (first, first_rows), (second, second_rows) = (arms[name] for name in ARMS)
    if first['executor'] != second['executor']:
        raise RefusedError(
            f'the arms ran on different executors: {first["executor"]} and {second["executor"]}'
        )
    if first['plan'] != second['plan']:
        raise RefusedError('the arms sent different plans')
    if first_rows.keys() != second_rows.keys():
        raise RefusedError(
            f'the arms hold different photos: {len(first_rows)} and {len(second_rows)}, '
            f'{len(first_rows.keys() ^ second_rows.keys())} only in one'
        )
    return arms


def detections(rows: dict[int, dict[str, Any]], truth: COCO) -> list[dict[str, Any]]:
    """The arm's people as COCO key-point results, in the pixels of each annotated photo."""
    joints = len(truth.loadCats([PERSON])[0]['keypoints'])
    found = []
    for image_id, row in rows.items():
        image = truth.imgs[image_id]
        for person in row['people']:
            values = person['keypoints']
            if len(values) != 3 * joints:
                raise RefusedError(
                    f'the model answers {len(values) // 3} key points, the annotations have {joints}'
                )
            keypoints = list(values)
            keypoints[0::3] = [x * image['width'] for x in values[0::3]]
            keypoints[1::3] = [y * image['height'] for y in values[1::3]]
            found.append(
                {
                    'image_id': image_id,
                    'category_id': PERSON,
                    'keypoints': keypoints,
                    'score': person['score'],
                }
            )
    return found


def average_precision(truth: COCO, rows: dict[int, dict[str, Any]]) -> dict[str, float]:
    """pycocotools' key-point AP, AP50 and AP75 of one arm over its photos."""
    found = detections(rows, truth)
    count = {'detections': len(found)}
    if not found:  # loadRes reads the first result to learn the kind, so it cannot take none
        return {'ap': 0.0, 'ap50': 0.0, 'ap75': 0.0} | count
    # pycocotools prints its progress and tables; the three figures are read from ``stats``
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation = COCOeval(truth, truth.loadRes(found), 'keypoints')
        evaluation.params.imgIds = sorted(rows)
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    ap, ap50, ap75 = (float(v) for v in evaluation.stats[:3])
    return {'ap': ap, 'ap50': ap50, 'ap75': ap75} | count


def compare(args: argparse.Namespace) -> int:
    arms = judged_arms(args)
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(args.annotations))
    if unknown := set(arms['fp32'][1]) - set(truth.imgs):
        raise RefusedError(f'{len(unknown)} photos of the arms are not in the annotations')
    header = arms['fp32'][0]
    result: dict[str, Any] = {
        'photos': len(arms['fp32'][1]),
        'annotated_photos': len(truth.imgs),
        'annotations_sha256': header['annotations_sha256'],
        'executor': header['executor'],
        'pose_model': header['pose_model'],
        'conf': header['conf'],
        'bar': args.bar,
    }
    for name, (_, rows) in arms.items():
        result[name] = average_precision(truth, rows)
    reference = result['fp32']['ap']
    if reference <= 0:  # -1 is pycocotools' "nothing to score"
        raise RefusedError(f'the fp32 arm scores AP {reference}: no ratio can be taken of it')
    result['ratio'] = result['fp16']['ap'] / reference
    result['met'] = result['ratio'] >= args.bar
    print(
        f'{result["pose_model"]} on {result["executor"]}, {result["photos"]} of '
        f'{result["annotated_photos"]} annotated photos'
    )
    for name in ARMS:
        arm = result[name]
        print(
            f'{name}: AP {arm["ap"]:.4f}, AP50 {arm["ap50"]:.4f}, AP75 {arm["ap75"]:.4f}, '
            f'{arm["detections"]} people answered'
        )
    verdict = 'keeps the bar' if result['met'] else 'below the bar'
    print(f'fp16 keeps {result["ratio"]:.4f} of fp32 (bar {args.bar}): {verdict}')
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return 0 if result['met'] else 1


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = ap.add_subparsers(dest='command', required=True)
    one = commands.add_parser('capture', help='one arm: send the photos, save the key points')
    one.add_argument('--root', type=Path, required=True, help='the folder of the annotated photos')
    one.add_argument('--annotations', type=Path, required=True, help='COCO person key-point JSON')
    one.add_argument('--url', required=True, help='the engine, host:port')
    one.add_argument('--metrics-url', required=True, help="the engine's metrics page")
    one.add_argument('--plan', type=Path, required=True, help='a plan with a pose task')
    one.add_argument('--out', type=Path, required=True, help='the arm file (JSON lines)')
    one.add_argument('--list', type=Path, help='file names, one a line (default: every photo)')
    one.add_argument('--in-flight', type=int, default=4)
    one.add_argument('--conf', type=float, default=CONF, help='suppression (default %(default)s)')
    two = commands.add_parser('compare', help='score both arms and hold FP16 to the bar')
    two.add_argument('--annotations', type=Path, required=True)
    two.add_argument('--fp32', type=Path, required=True, help='the FP32 arm file')
    two.add_argument('--fp16', type=Path, required=True, help='the FP16 arm file')
    two.add_argument(
        '--bar', type=float, default=BAR, help='share of FP32 AP (default %(default)s)'
    )
    two.add_argument('--out', type=Path, help='the figures as JSON')
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return capture(args) if args.command == 'capture' else compare(args)
    except RefusedError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
