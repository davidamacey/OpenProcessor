/** A thumbnail that fails to load is asked for twice more, after a wait, then replaced by a neutral tile. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { THUMB_RETRY_DELAYS_MS } from '$lib/thumbnailRetry';
import type { Crop } from '$lib/types';

vi.mock('$lib/sourceMissing', () => ({ fetchSourceMissing: vi.fn(async () => null) }));

const { default: CropCard } = await import('./CropCard.svelte');

let target: HTMLDivElement;
let instance: unknown;

beforeEach(() => {
  vi.useFakeTimers();
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(CropCard, {
    target,
    props: {
      crop: {
        id: 'c1',
        thumbnail_url: '/curation/projects/p/crops/c1/thumbnail?v=1&c=abc123def456',
        class_id: 3,
        class_name: 'widget_a',
        label_source: 'model_x',
        bbox_norm: { cx: 0.5, cy: 0.5, w: 0.4, h: 0.4 },
      } as unknown as Crop,
    },
  } as never);
  flushSync();
});
afterEach(() => {
  unmount(instance as never);
  target.remove();
  vi.useRealTimers();
});

const img = () => target.querySelector<HTMLImageElement>('img');
const fail = () => {
  img()!.dispatchEvent(new Event('error'));
  flushSync();
};

describe('CropCard thumbnail', () => {
  it('waits as long as a busy server asks before each fresh request, then shows a "No preview" tile', () => {
    const first = img()!.getAttribute('src')!;
    expect(target.querySelector('[data-testid="no-preview"]')).toBeNull();

    let last = first;
    for (const wait of THUMB_RETRY_DELAYS_MS) {
      fail();
      vi.advanceTimersByTime(wait - 1);
      flushSync();
      expect(img()!.getAttribute('src')).toBe(last);
      vi.advanceTimersByTime(1);
      flushSync();
      const next = img()!.getAttribute('src')!;
      expect(next).not.toBe(last);
      expect(next).toContain(first);
      expect(target.querySelector('[data-testid="no-preview"]')).toBeNull();
      last = next;
    }
    // `Retry-After` of a 503 `database_busy` (src/core/db_session.py)
    expect(THUMB_RETRY_DELAYS_MS[0]).toBeGreaterThanOrEqual(2000);

    fail();
    expect(img()).toBeNull();
    expect(target.querySelector('[data-testid="no-preview"]')!.textContent).toContain(
      'No preview',
    );
  });
});
