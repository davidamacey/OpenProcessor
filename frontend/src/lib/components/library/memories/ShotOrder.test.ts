import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { MemoryPhoto, TimelineDocument } from '$contracts/ts/libraryWire';
import ShotOrder from './ShotOrder.svelte';

const CAPTION = 'Golden hour by the river with the old stone bridge behind';

describe('ShotOrder', () => {
  it('lets a long caption wrap onto two lines with its full text as the tooltip, not cut to one', () => {
    const timeline = {
      items: [{ image_id: 'a', caption: CAPTION }],
    } as unknown as TimelineDocument;
    const photos = new Map([
      ['a', { image_id: 'a', alt: 'A photo', thumbnail_url: '/t/a', role: 'cover' }],
    ]) as unknown as ReadonlyMap<string, MemoryPhoto>;
    const el = mountUi(ShotOrder, { timeline, photos, onmove: vi.fn() });
    const caption = el.querySelector<HTMLElement>('[data-testid="shot-caption"]')!;
    expect(caption.textContent!.trim()).toBe(CAPTION);
    expect(caption.title).toBe(CAPTION);
    expect(caption.className).toContain('line-clamp-2');
    expect(caption.className).not.toContain('truncate');
    expect(el.querySelector('[data-testid="shot-row"]')!.textContent).toContain('Cover');
  });

  it('draws the served blur on the thumbnail of a shot, and covers a pending one', () => {
    const timeline = {
      items: [{ image_id: 'a' }, { image_id: 'b' }],
    } as unknown as TimelineDocument;
    const row = (id: string, over: object): [string, object] => [
      id,
      {
        image_id: id,
        alt: id,
        thumbnail_url: `/t/${id}`,
        aspect: 1.5,
        redact: [],
        redact_pending: false,
        ...over,
      },
    ];
    const photos = new Map([
      row('a', { redact: [{ kind: 'face', style: 'blur', box: [0.1, 0.1, 0.3, 0.4] }] }),
      row('b', { redact_pending: true }),
    ]) as unknown as ReadonlyMap<string, MemoryPhoto>;
    const el = mountUi(ShotOrder, { timeline, photos, onmove: vi.fn() });
    const rows = [...el.querySelectorAll('[data-testid="shot-row"]')];
    expect(rows[0]!.querySelector('[data-testid="redact-box"]')).not.toBeNull();
    expect(rows[1]!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
  });
});
