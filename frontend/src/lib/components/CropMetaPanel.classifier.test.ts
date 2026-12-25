/**
 * `<CropMetaPanel>` shows the classification model's own answer for a crop, whether or not its name is one of
 * the project's classes (mount-based).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { Crop } from '$lib/types';
import CropMetaPanel from './CropMetaPanel.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;
let urls: string[];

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
    class_name: 'widget_a',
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

const row = () => target.querySelector('[data-testid="meta-classifier"]');

describe('CropMetaPanel classifier suggestion', () => {
  it('shows the served name and confidence beside the class that stays', async () => {
    await render({
      classifier_class_name: 'widget_b',
      classifier_confidence: 0.7,
    });
    expect(row()!.textContent).toContain('widget_b');
    expect(row()!.textContent).toContain('70.0%');
    expect(row()!.previousElementSibling!.textContent).toBe('Classifier suggests');
  });

  it('has no row when no classifier answered', async () => {
    await render({ classifier_class_name: null, classifier_confidence: null });
    expect(row()).toBeNull();
  });
});
