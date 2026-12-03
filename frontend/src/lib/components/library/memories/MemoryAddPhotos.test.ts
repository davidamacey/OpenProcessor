import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import MemoryAddPhotos from './MemoryAddPhotos.svelte';

const getMemoryCandidates = vi.fn();
const addMemoryPhotos = vi.fn();
vi.mock('$lib/api_libraryMemories', () => ({
  getMemoryCandidates: (...a: unknown[]) => getMemoryCandidates(...a),
  addMemoryPhotos: (...a: unknown[]) => addMemoryPhotos(...a),
}));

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
const checks = () => [
  ...document.querySelectorAll<HTMLInputElement>('[data-testid="add-photo-check"]'),
];
const submit = () =>
  document.querySelector<HTMLButtonElement>('[data-testid="add-photos-submit"]')!;

beforeEach(() => {
  getMemoryCandidates.mockReset();
  addMemoryPhotos.mockReset();
});

function render() {
  const onadded = vi.fn();
  const onclose = vi.fn();
  mountUi(MemoryAddPhotos, { memoryId: 'm1', onadded, onclose });
  return { onadded, onclose };
}

describe('Add photos to a memory', () => {
  it('lists the served candidates and marks a utility photo with the served word', async () => {
    getMemoryCandidates.mockResolvedValue({
      photos: [candidate('p1'), candidate('p2', 'Screenshot')],
      next_cursor: null,
    });
    render();
    await settle();
    expect(checks()).toHaveLength(2);
    const marks = [...document.querySelectorAll('[data-testid="add-photo-mark"]')];
    expect(marks.map((m) => m.textContent!.trim())).toEqual(['Screenshot']);
  });

  it('cannot add until a photo is chosen, then posts the chosen ids once', async () => {
    getMemoryCandidates.mockResolvedValue({
      photos: [candidate('p1'), candidate('p2')],
      next_cursor: null,
    });
    let finish: (m: unknown) => void = () => {};
    addMemoryPhotos.mockImplementation(() => new Promise((r) => (finish = r)));
    const { onadded } = render();
    await settle();
    expect(submit().getAttribute('aria-disabled')).toBe('true');
    checks()[1]!.click();
    flushSync();
    expect(submit().textContent).toContain('Add 1 photo');
    submit().click();
    submit().click();
    await settle();
    expect(addMemoryPhotos).toHaveBeenCalledExactlyOnceWith('m1', ['p2']);
    finish({ memory_id: 'm1' });
    await settle();
    expect(onadded).toHaveBeenCalledExactlyOnceWith(['p2'], { memory_id: 'm1' });
  });

  it('reads the next page with the served cursor', async () => {
    getMemoryCandidates
      .mockResolvedValueOnce({ photos: [candidate('p1')], next_cursor: 'c2' })
      .mockResolvedValueOnce({ photos: [candidate('p2')], next_cursor: null });
    render();
    await settle();
    expect(getMemoryCandidates).toHaveBeenNthCalledWith(1, 'm1', null, expect.anything());
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent!.toLowerCase().includes('more'))!
      .click();
    await settle();
    expect(getMemoryCandidates).toHaveBeenNthCalledWith(2, 'm1', 'c2', expect.anything());
    expect(checks()).toHaveLength(2);
  });

  it('says why when the period has no photos left to add', async () => {
    getMemoryCandidates.mockResolvedValue({ photos: [], next_cursor: null });
    render();
    await settle();
    expect(document.querySelector('[data-testid="add-photos-empty"]')).not.toBeNull();
  });

  it('shows the failed read with a retry, and the served refusal of an add', async () => {
    getMemoryCandidates
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValueOnce({ photos: [candidate('p1')], next_cursor: null });
    addMemoryPhotos.mockRejectedValue(new Error('That photo is not from these days'));
    render();
    await settle();
    expect(document.body.textContent).toContain('The photos did not load');
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent!.includes('Retry'))!
      .click();
    await settle();
    checks()[0]!.click();
    flushSync();
    submit().click();
    await settle();
    expect(
      document.querySelector('[data-testid="add-photos-error"]')!.textContent,
    ).toContain('That photo is not from these days');
  });
});
