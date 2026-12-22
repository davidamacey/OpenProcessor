import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharingRecipient', () => ({ uploadToSharedAlbum: vi.fn() }));
vi.mock('$lib/api_sharing', () => ({ copyToSharedAlbum: vi.fn() }));
import { ApiError } from '$lib/api_errors';
import { uploadToSharedAlbum } from '$lib/api_sharingRecipient';
import { mountUi } from '$lib/test/mountUi';
import ContributeDialog from './ContributeDialog.svelte';

const upload = vi.mocked(uploadToSharedAlbum);
afterEach(() => upload.mockReset());

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const button = (text: string) =>
  [...document.querySelectorAll('button')].find((b) => b.textContent!.trim() === text);
const ok = { accepted: 1, refused: [] };

function open(n: number) {
  const onclose = vi.fn();
  const ondone = vi.fn();
  mountUi(ContributeDialog, { shareId: 's1', onclose, ondone });
  q('contribute-device')!.click();
  flushSync();
  const files = Array.from({ length: n }, (_, i) => new File(['x'], `f${i + 1}.jpg`));
  const input = q('contribute-input') as HTMLInputElement;
  Object.defineProperty(input, 'files', { value: files, configurable: true });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
  q('contribute-upload')!.click();
  return { onclose, ondone };
}

describe('ContributeDialog from this device', () => {
  it('sends one photo per request, counts them and can be stopped', async () => {
    let signal: AbortSignal | undefined;
    upload.mockImplementation((_id, files, s) => {
      if (files[0]!.name !== 'f4.jpg') return Promise.resolve(ok);
      signal = s;
      return new Promise((_resolve, reject) => {
        s!.addEventListener('abort', () => reject(new DOMException('', 'AbortError')));
      });
    });
    const { onclose, ondone } = open(12);
    await vi.waitFor(() =>
      expect(q('contribute-progress')!.textContent).toContain('3 of 12'),
    );
    expect(upload.mock.calls.map((c) => c[1].length)).toEqual([1, 1, 1, 1]);

    button('Stop')!.click();
    await vi.waitFor(() => expect(q('contribute-result')).not.toBeNull());
    expect(signal!.aborted).toBe(true);
    expect(upload).toHaveBeenCalledTimes(4);
    expect(q('contribute-result')!.textContent).toContain(
      'Stopped. 3 of 12 added, 9 not sent.',
    );
    expect(q('contribute-upload')!.textContent).toContain('Upload 9 photos');
    // The page reads the album again when the dialog closes, not under it.
    expect(ondone).not.toHaveBeenCalled();
    button('Close')!.click();
    expect(ondone).toHaveBeenCalledWith({ kind: 'upload', count: 3 });
    expect(onclose).toHaveBeenCalled();
  });

  it('closes by itself once every photo is added', async () => {
    upload.mockResolvedValue(ok);
    const { onclose, ondone } = open(2);
    await vi.waitFor(() => expect(onclose).toHaveBeenCalled());
    expect(ondone).toHaveBeenCalledWith({ kind: 'upload', count: 2 });
  });

  it('keeps going past a refused photo and shows the served reason', async () => {
    upload
      .mockResolvedValueOnce({ accepted: 0, refused: ['Too big.'] })
      .mockResolvedValue(ok);
    const { onclose } = open(3);
    await vi.waitFor(() => expect(q('contribute-result')).not.toBeNull());
    expect(q('contribute-result')!.textContent).toContain('2 of 3 added.');
    expect(q('contribute-error')!.textContent).toContain('Too big.');
    expect(upload).toHaveBeenCalledTimes(3);
    expect(onclose).not.toHaveBeenCalled();
  });

  it('stops at a limit that refuses every photo after it, and offers the rest again', async () => {
    upload
      .mockResolvedValueOnce(ok)
      .mockRejectedValue(new ApiError(413, '/x', { detail: 'This album is full.' }));
    open(5);
    await vi.waitFor(() => expect(q('contribute-result')).not.toBeNull());
    expect(upload).toHaveBeenCalledTimes(2);
    expect(q('contribute-result')!.textContent).toContain('1 of 5 added, 4 not sent.');
    expect(q('contribute-error')!.textContent).toContain('This album is full.');
  });
});
