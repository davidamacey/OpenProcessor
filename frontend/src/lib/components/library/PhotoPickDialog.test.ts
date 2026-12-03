import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import PhotoPickDialog from './PhotoPickDialog.svelte';

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const candidate = (id: string, mark: string | null = null) => ({
  image_id: id,
  alt: `Photo ${id}`,
  thumbnail_url: `/t/${id}`,
  mark,
});
const ids = () =>
  [...document.querySelectorAll<HTMLInputElement>('[data-testid="add-photo-check"]')].map(
    (c) => c.dataset.imageId,
  );
const press = (testid: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${testid}"]`)!.click();

function render(
  read: ReturnType<typeof vi.fn>,
  add = vi.fn().mockResolvedValue(undefined),
) {
  const onclose = vi.fn();
  mountUi(PhotoPickDialog, {
    label: 'Add photos to this album',
    lead: 'The lead.',
    empty: 'Nothing is left.',
    read,
    add,
    onclose,
  });
  return { add, onclose };
}

describe('PhotoPickDialog', () => {
  it('shows the served lead, pages the candidates by the served cursor and shows each mark', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce({
        photos: [candidate('p1'), candidate('p2', 'You took it out')],
        next_cursor: 'c2',
      })
      .mockResolvedValueOnce({ photos: [candidate('p3')], next_cursor: null });
    render(read);
    await settle();
    expect(document.body.textContent).toContain('The lead.');
    expect(ids()).toEqual(['p1', 'p2']);
    expect(read.mock.calls[0]![0]).toBeNull();
    press('add-photos-more');
    await settle();
    expect(read.mock.calls[1]![0]).toBe('c2');
    expect(ids()).toEqual(['p1', 'p2', 'p3']);
    expect(document.querySelector('[data-testid="add-photos-more"]')).toBeNull();
    const marks = [...document.querySelectorAll('[data-testid="add-photo-mark"]')];
    expect(marks.map((m) => m.textContent!.trim())).toEqual(['You took it out']);
  });

  it('adds the chosen photos kept across pages, and says why when nothing is left', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce({ photos: [candidate('p1')], next_cursor: 'c2' })
      .mockResolvedValueOnce({ photos: [candidate('p2')], next_cursor: null });
    const { add } = render(read);
    await settle();
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    press('add-photos-more');
    await settle();
    document.querySelector<HTMLInputElement>('[data-image-id="p2"]')!.click();
    flushSync();
    press('add-photos-submit');
    await settle();
    expect(add).toHaveBeenCalledExactlyOnceWith(['p1', 'p2']);
  });

  it('says the served empty sentence for a list with no photo', async () => {
    render(vi.fn().mockResolvedValue({ photos: [], next_cursor: null }));
    await settle();
    expect(
      document.querySelector('[data-testid="add-photos-empty"]')!.textContent,
    ).toContain('Nothing is left.');
  });

  it('with nothing to choose there is no Add button: the dialog only closes', async () => {
    const { onclose } = render(
      vi.fn().mockResolvedValue({ photos: [], next_cursor: null }),
    );
    await settle();
    expect(document.querySelector('[data-testid="add-photos-submit"]')).toBeNull();
    const close = [...document.querySelectorAll('button')].find(
      (b) => b.textContent!.trim() === 'Close',
    )!;
    close.click();
    expect(onclose).toHaveBeenCalledOnce();
  });

  it('Add says why it waits until a photo is chosen, and the tick is a 24 px target', async () => {
    render(vi.fn().mockResolvedValue({ photos: [candidate('p1')], next_cursor: null }));
    await settle();
    const submit = document.querySelector<HTMLButtonElement>(
      '[data-testid="add-photos-submit"]',
    )!;
    expect(submit.getAttribute('aria-disabled')).toBe('true');
    expect(submit.title).toBe('Choose at least one photo first.');
    const tick = document.querySelector('[data-testid="add-photo-check"]')!;
    expect(tick.className).toContain('size-6');
    expect(tick.className).toContain('touch:size-8');
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    expect(submit.hasAttribute('aria-disabled')).toBe(false);
    expect(submit.textContent).toContain('Add 1 photo');
  });
});
