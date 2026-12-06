import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { PhotoTextLine } from '$contracts/ts/libraryWire';

vi.mock('$lib/api_libraryViewer', () => ({ getPhotoTextLines: vi.fn() }));
import { getPhotoTextLines } from '$lib/api_libraryViewer';
import TextLayer from '$lib/components/library/viewer/TextLayer.svelte';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

const line = (seq: number, text: string, y: number): PhotoTextLine => ({
  seq,
  text,
  box: [0.1, y, 0.6, y + 0.08],
  polygon: null,
  score: 0.9,
});

afterEach(() => {
  vi.mocked(getPhotoTextLines).mockReset();
  vi.restoreAllMocks();
});

async function mount(lines: PhotoTextLine[]) {
  vi.mocked(getPhotoTextLines).mockResolvedValue({ image_id: 'p1', lines });
  const host = mountUi(TextLayer, { imageId: 'p1', width: 1000, height: 600 });
  await vi.waitFor(() =>
    expect(host.querySelector('[data-testid=text-loading]')).toBeNull(),
  );
  flushSync();
  return host;
}

const key = (host: HTMLElement, k: string, init: KeyboardEventInit = {}) => {
  host
    .querySelector<HTMLElement>('[data-testid=text-layer]')!
    .dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, ...init }));
  flushSync();
};

describe('TextLayer', () => {
  it('draws each served line as text at its box and never as markup', async () => {
    const host = await mount([
      line(0, 'Rua Augusta 24', 0.2),
      line(1, '<img src=x onerror=alert(1)>', 0.4),
    ]);
    const spans = host.querySelectorAll('[data-testid=text-line]');
    expect(spans).toHaveLength(2);
    expect(spans[0]!.textContent).toBe('Rua Augusta 24');
    expect(spans[1]!.textContent).toBe('<img src=x onerror=alert(1)>');
    expect(host.querySelector('img')).toBeNull();
    expect((spans[0] as HTMLElement).style.left).toBe('10%');
  });

  it('marks each line as drawn at the size of the printed text it covers', async () => {
    const host = await mount([line(0, 'Rua Augusta 24', 0.2)]);
    // The audit reads this to know the line is as small as the text it selects, on purpose.
    expect(
      host.querySelector('[data-testid=text-line]')!.getAttribute('data-target-size'),
    ).toBe('drawn');
  });

  it('says nothing was found when the photo has no lines', async () => {
    const host = await mount([]);
    expect(host.querySelector('[data-testid=text-empty]')!.textContent).toContain(
      'No text was found',
    );
  });

  it('shows the failure and reads again on Try again', async () => {
    vi.mocked(getPhotoTextLines).mockRejectedValueOnce(new Error('down'));
    const host = mountUi(TextLayer, { imageId: 'p1', width: 1000, height: 600 });
    await vi.waitFor(() =>
      expect(host.querySelector('[data-testid=text-failed]')).not.toBeNull(),
    );
    vi.mocked(getPhotoTextLines).mockResolvedValue({
      image_id: 'p1',
      lines: [line(0, 'ok', 0.1)],
    });
    host.querySelector<HTMLButtonElement>('[data-testid=text-retry]')!.click();
    await vi.waitFor(() =>
      expect(host.querySelectorAll('[data-testid=text-line]')).toHaveLength(1),
    );
  });

  it('picks lines with the keys and Ctrl+C copies them with a toast that counts them', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    const push = vi.spyOn(toastStore, 'success');
    const host = await mount([
      line(0, 'one', 0.1),
      line(1, 'two', 0.3),
      line(2, 'three', 0.5),
    ]);
    key(host, 'ArrowDown');
    key(host, ' ');
    key(host, 'ArrowDown');
    key(host, 'ArrowDown');
    key(host, ' ');
    key(host, 'c', { ctrlKey: true });
    await vi.waitFor(() => expect(writeText).toHaveBeenCalledWith('one\nthree'));
    await vi.waitFor(() => expect(push).toHaveBeenCalledWith('Copied 2 lines'));
  });

  it('copies the active line alone when none is picked, as one line', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    const push = vi.spyOn(toastStore, 'success');
    const host = await mount([line(0, 'one', 0.1), line(1, 'two', 0.3)]);
    key(host, 'ArrowDown');
    key(host, 'ArrowDown');
    key(host, 'c', { ctrlKey: true });
    await vi.waitFor(() => expect(writeText).toHaveBeenCalledWith('two'));
    await vi.waitFor(() => expect(push).toHaveBeenCalledWith('Copied 1 line'));
  });
});
