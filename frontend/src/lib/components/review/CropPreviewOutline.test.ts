import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import CropPreviewOutline from './CropPreviewOutline.svelte';

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;
const asked: string[] = [];

/** Lets the fetch and its state change land (bounded: 50 turns of the event loop). */
async function settle(): Promise<void> {
  for (let i = 0; i < 50; i++) {
    await new Promise((resolve) => setTimeout(resolve, 0));
    flushSync();
  }
}

function show(mode: 'tight' | 'context', naturalWidth = 400, naturalHeight = 200): void {
  instance = mount(CropPreviewOutline, {
    target,
    props: { cropId: 'c1', mode, boxKey: 'k', naturalWidth, naturalHeight },
  });
}

beforeEach(() => {
  asked.length = 0;
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      asked.push(String(url));
      return json({ box: [0.25, 0.1, 0.75, 0.9] });
    }),
  );
  target = document.createElement('div');
  document.body.appendChild(target);
});
afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target.remove();
  vi.unstubAllGlobals();
});

describe('CropPreviewOutline', () => {
  it('draws the served box over the picture in the picture’s own pixels', async () => {
    show('context');
    await settle();

    const rect = target.querySelector('[data-testid="crop-preview-outline"] rect');
    expect(rect).not.toBeNull();
    expect(Number(rect?.getAttribute('x'))).toBeCloseTo(100);
    expect(Number(rect?.getAttribute('y'))).toBeCloseTo(20);
    expect(Number(rect?.getAttribute('width'))).toBeCloseTo(200);
    expect(Number(rect?.getAttribute('height'))).toBeCloseTo(160);
    expect(target.querySelector('svg')?.getAttribute('viewBox')).toBe('0 0 400 200');
  });

  it('asks for the box with the context cut', async () => {
    show('context');
    await settle();

    expect(asked).toHaveLength(1);
    expect(asked[0]).toContain('/crops/c1/preview_box?pad=0.6');
  });

  it('draws nothing in tight mode and asks nothing', async () => {
    show('tight');
    await settle();

    expect(target.querySelector('svg')).toBeNull();
    expect(asked).toEqual([]);
  });

  it('draws nothing until the picture has a size', async () => {
    show('context', 0, 0);
    await settle();

    expect(target.querySelector('svg')).toBeNull();
  });

  it('draws nothing when the server cannot place the box', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => json({ detail: 'x' }, 409)),
    );
    show('context');
    await settle();

    expect(target.querySelector('svg')).toBeNull();
  });
});
