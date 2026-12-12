/**
 * `<CropMetaPanel>` draws the served pose key points as a skeleton over the source image
 * (mount-based): the joints and bones of a 17-point pose, only when the shown crop carries
 * key points, beside the mask outline of an open-vocabulary crop.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { Crop } from '$lib/types';
import { COCO_EDGES, COCO_KEYPOINTS } from '$lib/pose/skeleton';
import CropMetaPanel from './CropMetaPanel.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;
let urls: string[];

const POSE = Array.from({ length: COCO_KEYPOINTS }, (_, i) => [0.1 + i / 40, 0.3, 0.9]);

beforeEach(() => {
  urls = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      const u = String(url);
      urls.push(u);
      const body = u.endsWith('/images/img-1')
        ? {
            image: { width: 800, height: 600, source: 'src', file_url: '/f/x/file?c=k' },
            items: [],
            boxes: [],
            detectors: [],
          }
        : u.endsWith('/history')
          ? { crop_id: 'crop-1', entries: [] }
          : {};
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    }),
  );
});
afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
  vi.unstubAllGlobals();
});

async function render(over: Partial<Crop>) {
  const crop = {
    id: 'crop-1',
    image_id: 'img-1',
    bbox_norm: { cx: 0.5, cy: 0.5, w: 0.5, h: 0.5 },
    class_id: 3,
    class_name: 'person',
    cluster_id: 7,
    label_confidence: 0.9,
    label_source: 'model',
    class_source: 'model',
    updated_at: '',
    slots: {},
    ...over,
  } as unknown as Crop;
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(CropMetaPanel, { target, props: { crop } } as never);
  await vi.waitFor(() =>
    expect(urls.some((u) => u.endsWith('/images/img-1'))).toBe(true),
  );
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
}

const count = (id: string) => target.querySelectorAll(`[data-testid="${id}"]`).length;

describe('CropMetaPanel pose skeleton', () => {
  it('draws every joint and bone of the served key points', async () => {
    await render({ keypoints: POSE });
    await vi.waitFor(() => expect(count('overlay-extra-skeleton')).toBe(1));
    expect(count('overlay-skeleton-joint')).toBe(COCO_KEYPOINTS);
    expect(count('overlay-skeleton-bone')).toBe(COCO_EDGES.length);
  });

  it('draws no skeleton for a crop without key points', async () => {
    await render({ keypoints: null });
    expect(count('overlay-extra-skeleton')).toBe(0);
  });
});
