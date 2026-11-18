import { describe, expect, it } from 'vitest';
import { imageBox } from '$lib/test/fixtures/imageDetail';
import type { DetectorView } from '$lib/types_images';
import { detectorOf, visibleBoxes } from './detectorVisibility';

const v1: DetectorView = {
  id: 'yolo@1',
  name: 'yolo',
  version: '1',
  label: 'yolo (1)',
  n_boxes: 1,
};
const v2: DetectorView = {
  id: 'yolo@2',
  name: 'yolo',
  version: '2',
  label: 'yolo (2)',
  n_boxes: 1,
};
const plates: DetectorView = {
  id: 'plates',
  name: 'plates',
  version: null,
  label: 'plates',
  n_boxes: 1,
};
const detectors = [v1, v2, plates];

const a = imageBox({ crop_id: 'a', detector: 'yolo', detector_version: '1' });
const b = imageBox({ crop_id: 'b', detector: 'yolo', detector_version: '2' });
const c = imageBox({ crop_id: 'c', detector: 'plates', detector_version: null });
const drawn = imageBox({ crop_id: 'drawn', detector: null, detector_version: null });
const boxes = [a, b, c, drawn];
const ids = (list: { crop_id: string }[]) => list.map((x) => x.crop_id);

describe('visibleBoxes', () => {
  it('draws everything when nothing is switched off', () => {
    expect(visibleBoxes(boxes, detectors, new Set())).toBe(boxes);
  });

  it('hides only the boxes of a switched-off detector id', () => {
    expect(ids(visibleBoxes(boxes, detectors, new Set(['plates'])))).toEqual([
      'a',
      'b',
      'drawn',
    ]);
  });

  it('treats two versions of one model as two detectors', () => {
    expect(ids(visibleBoxes(boxes, detectors, new Set(['yolo@1'])))).toEqual([
      'b',
      'c',
      'drawn',
    ]);
    expect(ids(visibleBoxes(boxes, detectors, new Set(['yolo@2'])))).toEqual([
      'a',
      'c',
      'drawn',
    ]);
  });

  it('never hides a box with no detector', () => {
    const all = new Set(detectors.map((d) => d.id));
    expect(ids(visibleBoxes(boxes, detectors, all))).toEqual(['drawn']);
  });

  it('keeps a box whose detector the answer does not list', () => {
    const odd = imageBox({ crop_id: 'odd', detector: 'other', detector_version: '9' });
    expect(detectorOf(odd, detectors)).toBeNull();
    expect(ids(visibleBoxes([odd], detectors, new Set(['yolo@1'])))).toEqual(['odd']);
  });
});
