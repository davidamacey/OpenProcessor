"""Make the list of objects the mask proof is run on (``tests/live/vision_mask_objects.json``) again.

The choice is fixed by rule and by image number, never by how well a model does: the images of COCO
val2017 are walked in the order of their numbers; an image gives the object with the lowest annotation
number that is no crowd, covers at least 96 x 96 pixels (COCO's "large", by the annotation's ``area``)
and is the only annotation of its class in the photo; the first 10 images that give one are the list.
No picture is read or written: the list holds numbers, names, the true masks as run lengths and the
credit and licence of each photo.

    python -m scripts.validation.mask_objects --annotations annotations_trainval2017.zip \
        --out tests/live/vision_mask_objects.json
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pycocotools import mask as coco_mask

from scripts.validation.mask_measures import coco_runs, farthest_point


COUNT = 10
MIN_AREA_PX = 96 * 96
MEMBER = 'annotations/instances_val2017.json'
CC_BY_4 = {'name': 'CC BY 4.0', 'url': 'https://creativecommons.org/licenses/by/4.0/'}
CREDIT = (
    'Object masks, boxes and class names from the COCO 2017 annotations (COCO Consortium, '
    'https://cocodataset.org). Each photo has its own Flickr licence, stated with its object; no photo '
    'is copied here.'
)


def pick(instances: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(image, annotation)`` of the first ``COUNT`` images, by number, that hold an object that fits.

    Raises:
        ValueError: fewer than ``COUNT`` images hold one.
    """
    of_image: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in instances['annotations']:
        of_image[annotation['image_id']].append(annotation)
    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for image in sorted(instances['images'], key=lambda entry: entry['id']):
        annotations = of_image[image['id']]
        of_class = Counter(a['category_id'] for a in annotations)
        fit = [
            a
            for a in annotations
            if not a['iscrowd'] and a['area'] >= MIN_AREA_PX and of_class[a['category_id']] == 1
        ]
        if fit:
            chosen.append((image, min(fit, key=lambda a: a['id'])))
        if len(chosen) == COUNT:
            return chosen
    raise ValueError(f'only {len(chosen)} images hold an object that fits, {COUNT} are needed')


def entry(
    image: dict[str, Any],
    annotation: dict[str, Any],
    names: dict[int, str],
    licences: dict[int, Any],
) -> dict[str, Any]:
    """One object of the list."""
    height, width = image['height'], image['width']
    parts = coco_mask.frPyObjects(annotation['segmentation'], height, width)
    truth = coco_mask.decode(coco_mask.merge(parts)).astype(bool)
    x, y = farthest_point(truth)
    licence = licences[image['license']]
    return {
        'image_id': image['id'],
        'file_name': image['file_name'],
        'photo_url': image['coco_url'],
        'licence': {'name': licence['name'], 'url': licence['url']},
        'width_px': width,
        'height_px': height,
        'annotation_id': annotation['id'],
        'category_id': annotation['category_id'],
        'category_name': names[annotation['category_id']],
        'bbox_px': annotation['bbox'],
        'area_px': annotation['area'],
        'click': {'x': round(x, 6), 'y': round(y, 6)},
        'mask': {'size': [height, width], 'counts': coco_runs(truth)},
    }


def document(instances: dict[str, Any]) -> str:
    """The list as JSON, one line for each object."""
    names = {c['id']: c['name'] for c in instances['categories']}
    licences = {entry_['id']: entry_ for entry_ in instances['licenses']}
    head = {
        'source': 'COCO 2017 validation (instances_val2017.json)',
        'credit': CREDIT,
        'annotations_licence': CC_BY_4,
        'made_by': 'scripts/validation/mask_objects.py, which states the rule of the choice',
    }
    objects = ',\n'.join(
        '    ' + json.dumps(entry(image, annotation, names, licences))
        for image, annotation in pick(instances)
    )
    opening = json.dumps(head, indent=2).removesuffix('\n}')
    return f'{opening},\n  "objects": [\n{objects}\n  ]\n}}\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n', 1)[0])
    parser.add_argument(
        '--annotations', type=Path, required=True, help='the annotations zip of COCO'
    )
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with zipfile.ZipFile(args.annotations) as archive:
        instances = json.loads(archive.read(MEMBER))
    args.out.write_text(document(instances), encoding='utf-8')


if __name__ == '__main__':
    main()
