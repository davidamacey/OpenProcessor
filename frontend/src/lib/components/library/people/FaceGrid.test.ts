import { describe, expect, it } from 'vitest';
import type { FaceCard } from '$contracts/ts/libraryWire';
import { CursorList } from '$lib/components/library/people/cursorList.svelte';
import FaceGrid from '$lib/components/library/people/FaceGrid.svelte';
import { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi, snip } from '$lib/test/mountUi';

laidOut();

const face = (n: number): FaceCard => ({
  face_id: `f${n}`,
  image_id: `i${n}`,
  thumbnail_url: `/curation/projects/p/library/faces/f${n}/thumbnail?c=0123456789ab`,
  score: null,
  state: 'confirmed',
  quality: null,
});

async function grid(count: number): Promise<HTMLElement> {
  const list = new CursorList<FaceCard>(async () => ({
    items: Array.from({ length: count }, (_, i) => face(i)),
    next_cursor: null,
    total: count,
    total_capped: false,
    total_unknown: false,
  }));
  await list.load();
  const host = mountUi(FaceGrid, {
    list,
    selection: new FaceSelection(
      () => list.total,
      () => ({ source: 'suggestions', state: null }),
    ),
    empty: snip('<p>none</p>'),
    failedTitle: 'Faces did not load',
    label: 'Faces',
  });
  await settle();
  return host;
}

describe('FaceGrid', () => {
  it('fetches the first screen of tiles at once and first, and the rest when they scroll near', async () => {
    const host = await grid(400);
    const tiles = [...host.querySelectorAll<HTMLElement>('[data-testid="face-tile"]')];
    const imgs = tiles.map((t) => t.querySelector('img')!);
    expect(imgs.length).toBeGreaterThan(24);
    const index = (img: HTMLImageElement) =>
      Number(img.closest('[data-face-id]')!.getAttribute('data-face-id')!.slice(1));
    for (const img of imgs) {
      const first = index(img) < 24;
      expect(img.getAttribute('loading')).toBe(first ? 'eager' : 'lazy');
      expect(img.getAttribute('fetchpriority')).toBe(first ? 'high' : null);
    }
  });
});
