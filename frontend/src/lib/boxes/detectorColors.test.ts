import { describe, expect, it } from 'vitest';
import { imageBox } from '$lib/test/fixtures/imageDetail';
import type { DetectorView } from '$lib/types_images';
import { detectorColorOf, detectorColorById, DETECTOR_COLORS } from './detectorColors';

function det(id: string, name = id, version: string | null = null): DetectorView {
  return { id, name, version, label: id, n_boxes: 1 };
}

const two = [det('a@1', 'a', '1'), det('b', 'b')];

describe('detectorColorById', () => {
  it('gives each served detector its own colour, in the served order', () => {
    const a = detectorColorById(two, 'a@1');
    const b = detectorColorById(two, 'b');
    expect(a).toBe(DETECTOR_COLORS[0]);
    expect(b).toBe(DETECTOR_COLORS[1]);
    expect(a).not.toBe(b);
  });

  it('draws no colour for a photo with a single detector: nothing to tell apart', () => {
    expect(detectorColorById([det('a')], 'a')).toBeNull();
  });

  it('draws no colour for an id the photo does not list', () => {
    expect(detectorColorById(two, 'zzz')).toBeNull();
  });

  it('reuses colours after the last one rather than failing', () => {
    const many = Array.from({ length: DETECTOR_COLORS.length + 1 }, (_, i) =>
      det(`d${i}`),
    );
    expect(detectorColorById(many, `d${DETECTOR_COLORS.length}`)).toBe(
      DETECTOR_COLORS[0],
    );
  });
});

describe('detectorColorOf', () => {
  it('takes the colour of the detector that found the box', () => {
    const box = imageBox({ crop_id: 'x', detector: 'b', detector_version: null });
    expect(detectorColorOf(box, two)).toBe(DETECTOR_COLORS[1]);
  });

  it('gives a person-drawn box no detector colour', () => {
    const box = imageBox({ crop_id: 'x', detector: null, detector_version: null });
    expect(detectorColorOf(box, two)).toBeNull();
  });
});
