import { describe, expect, it } from 'vitest';
import { COCO_EDGES, COCO_KEYPOINTS, skeletonShapes } from './skeleton';

const full = (v = 1): number[][] =>
  Array.from({ length: COCO_KEYPOINTS }, (_, i) => [i / 20, 0.5, v]);

describe('skeletonShapes', () => {
  it('draws every joint and every edge of a fully visible 17-point pose', () => {
    const [s] = skeletonShapes(full());
    expect(s?.kind).toBe('skeleton');
    if (s?.kind !== 'skeleton') throw new Error('not a skeleton');
    expect(s.joints).toHaveLength(17);
    expect(s.bones).toHaveLength(COCO_EDGES.length);
    expect(s.bones[0]).toEqual([
      full()[COCO_EDGES[0]![0]]![0],
      0.5,
      full()[COCO_EDGES[0]![1]]![0],
      0.5,
    ]);
  });

  it('skips joints below the visibility cut and the edges that touch them', () => {
    const kp = full();
    kp[5] = [0.3, 0.3, 0.1];
    const [s] = skeletonShapes(kp);
    if (s?.kind !== 'skeleton') throw new Error('not a skeleton');
    expect(s.joints).toHaveLength(16);
    const touching = COCO_EDGES.filter(([a, b]) => a === 5 || b === 5).length;
    expect(s.bones).toHaveLength(COCO_EDGES.length - touching);
  });

  it('draws the joints only when the model is not the 17-point layout', () => {
    const kp = Array.from({ length: 5 }, () => [0.2, 0.2, 1]);
    const [s] = skeletonShapes(kp);
    if (s?.kind !== 'skeleton') throw new Error('not a skeleton');
    expect(s.joints).toHaveLength(5);
    expect(s.bones).toHaveLength(0);
  });

  it('draws nothing for no key points', () => {
    expect(skeletonShapes(null)).toEqual([]);
    expect(skeletonShapes([])).toEqual([]);
  });
});
