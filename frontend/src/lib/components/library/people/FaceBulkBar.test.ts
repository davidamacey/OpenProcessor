import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_libraryPeople', () => ({
  actOnFaces: vi.fn(),
  moveFaces: vi.fn(),
  getPeople: vi.fn(),
  PEOPLE_PAGE_LIMIT: 60,
}));
import { actOnFaces } from '$lib/api_libraryPeople';
import type { FaceCard } from '$contracts/ts/libraryWire';
import { CursorList } from '$lib/components/library/people/cursorList.svelte';
import { FaceBulk } from '$lib/components/library/people/faceBulk.svelte';
import { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
import { mountUi } from '$lib/test/mountUi';
import FaceBulkBar from './FaceBulkBar.svelte';

const face = (id: string): FaceCard => ({
  face_id: id,
  image_id: `img-${id}`,
  thumbnail_url: `/t/${id}`,
  score: 0.9,
  state: 'suggested',
  quality: 0.8,
});

async function bar(total: number, next: string | null, loaded = 3) {
  const list = new CursorList<FaceCard>(async () => ({
    items: Array.from({ length: loaded }, (_, i) => face(`f${i + 1}`)),
    next_cursor: next,
    total,
    total_capped: false,
    total_unknown: false,
  }));
  await list.load();
  const selection = new FaceSelection(
    () => list.total,
    () => ({ source: 'suggestions', state: null }),
  );
  const bulk = new FaceBulk({
    personId: () => 'p1',
    name: () => 'Ana',
    list,
    selection,
    yesLeaves: () => true,
    onchanged: () => undefined,
  });
  const target = mountUi(FaceBulkBar, {
    list,
    selection,
    bulk,
    personId: 'p1',
    name: 'Ana',
    testid: 'bar',
  });
  return { list, selection, bulk, target };
}

const q = (t: HTMLElement, id: string) =>
  t.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

describe('FaceBulkBar', () => {
  it('offers "Select all N" only while the server has more than is loaded', async () => {
    const more = await bar(120, 'c1');
    expect(q(more.target, 'bar-select-all')?.textContent).toContain('Select all 120');
    expect(q(more.target, 'bar-select-loaded')?.textContent).toContain('(3)');
    const whole = await bar(3, null);
    expect(q(whole.target, 'bar-select-all')).toBeNull();
  });

  it('chooses the loaded faces, then the whole list, and shows the count', async () => {
    const { target, selection } = await bar(120, 'c1');
    q(target, 'bar-select-loaded')!.click();
    flushSync();
    expect(selection.count).toBe(3);
    expect(q(target, 'bar-count')?.textContent).toBe('3 faces selected');
    q(target, 'bar-select-all')!.click();
    flushSync();
    expect(selection.whole).toBe(true);
    expect(q(target, 'bar-count')?.textContent).toBe('120 faces selected');
  });

  it("has no bar of acts until something is chosen, then the three bulk acts in the person's words", async () => {
    const { target, selection } = await bar(3, null);
    expect(q(target, 'bar-confirm')).toBeNull();
    selection.toggle('f1');
    flushSync();
    expect(q(target, 'bar-confirm')?.getAttribute('aria-label')).toBe('Confirm as Ana');
    expect(q(target, 'bar-reject')?.getAttribute('aria-label')).toBe('Not Ana');
    expect(q(target, 'bar-move')?.getAttribute('aria-label')).toBe(
      'Move to another person',
    );
  });

  it('shows the two main acts in words on a phone, where an icon has no tooltip', async () => {
    const { target, selection } = await bar(3, null);
    selection.toggle('f1');
    flushSync();
    const phone = (id: string) =>
      q(target, id)!.querySelector('.md\\:hidden')?.textContent?.trim();
    expect(phone('bar-confirm')).toBe('Confirm');
    expect(phone('bar-reject')).toBe('Not Ana');
    expect(phone('bar-move')).toBeUndefined();
  });

  it('a press on an act opens the counted question: it asks the server to count, it writes nothing', async () => {
    vi.mocked(actOnFaces).mockResolvedValue({
      n_faces: 1,
      n_photos: 1,
      n_skipped: 0,
      dry_run: true,
      person_id: 'p1',
      op_id: null,
    });
    const { target, selection, bulk } = await bar(3, null);
    selection.toggle('f1');
    flushSync();
    q(target, 'bar-confirm')!.click();
    await vi.waitFor(() => expect(bulk.preview?.n_faces).toBe(1));
    expect(actOnFaces).toHaveBeenCalledWith('confirm', 'p1', {
      face_ids: ['f1'],
      dry_run: true,
    });
    expect(bulk.act).toBe('confirm');
  });

  it('refuses more faces than one act takes, saying why on every bulk act', async () => {
    const { target, selection } = await bar(6000, 'c1');
    selection.selectAll();
    flushSync();
    const confirm = q(target, 'bar-confirm')!;
    expect(confirm.getAttribute('aria-disabled') === 'true' || confirm.disabled).toBe(
      true,
    );
    expect(confirm.getAttribute('title')).toMatch(/5,000/);
    expect(q(target, 'bar-select-all')?.getAttribute('title')).toMatch(/5,000/);
  });
});
