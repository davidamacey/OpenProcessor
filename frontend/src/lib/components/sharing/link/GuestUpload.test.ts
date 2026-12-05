import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { linkView } from '$lib/test/fixtures/sharingLink';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ putGuestName: vi.fn() }));
vi.mock('$lib/api_sharing', () => api);
const up = vi.hoisted(() => ({ uploadToLink: vi.fn() }));
vi.mock('./linkUpload', () => up);

import GuestUpload from './GuestUpload.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const file = (name: string) => new File(['x'], name, { type: 'image/jpeg' });

function choose(el: HTMLElement, files: File[]): void {
  const input = q(el, 'guest-files') as HTMLInputElement;
  Object.defineProperty(input, 'files', { value: files, configurable: true });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

describe('GuestUpload', () => {
  it('asks for a name first, once, and offers no files until it is saved', async () => {
    api.putGuestName.mockResolvedValue({});
    const el = mountUi(GuestUpload, {
      linkId: 'l1',
      view: linkView({ allow_upload: true }),
      ondone: vi.fn(),
    });
    expect(q(el, 'guest-files')).toBeNull();
    const name = q(el, 'guest-name') as HTMLInputElement;
    name.value = '  Grandma ';
    name.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    q(el, 'guest-name-form')!.dispatchEvent(new Event('submit', { cancelable: true }));
    await vi.waitFor(() => expect(q(el, 'guest-files')).not.toBeNull());
    expect(api.putGuestName).toHaveBeenCalledWith('l1', { name: 'Grandma' });
  });

  it('draws the name label as a target of at least 24 px, the box the audit measures for a field', () => {
    const el = mountUi(GuestUpload, {
      linkId: 'l1',
      view: linkView({ allow_upload: true }),
      ondone: vi.fn(),
    });
    expect(el.querySelector('label[for=guest-name]')!.classList.contains('min-h-6')).toBe(
      true,
    );
  });

  it('skips the name when the visit already has one, and shows the served limits', () => {
    const el = mountUi(GuestUpload, {
      linkId: 'l1',
      view: linkView({
        allow_upload: true,
        guest_name: 'Grandma',
        upload_files_left: 188,
        upload_bytes_left: 2_000_000_000,
      }),
      ondone: vi.fn(),
    });
    expect(q(el, 'guest-name-form')).toBeNull();
    expect(q(el, 'guest-limits')!.textContent).toBe(
      'This link takes 188 more photos and 2.0 GB more.',
    );
  });

  it('sends the photos one at a time, shows each answer and refreshes the page after', async () => {
    up.uploadToLink
      .mockResolvedValueOnce({ accepted: true, text: null })
      .mockResolvedValueOnce({
        accepted: false,
        text: "'.exe' is not an accepted extension.",
      });
    const ondone = vi.fn();
    const el = mountUi(GuestUpload, {
      linkId: 'l1',
      view: linkView({ allow_upload: true, guest_name: 'Grandma' }),
      ondone,
    });
    choose(el, [file('a.jpg'), file('b.exe')]);
    await vi.waitFor(() => expect(ondone).toHaveBeenCalledOnce());
    const rows = [...el.querySelectorAll('[data-testid=guest-row]')];
    expect(rows.map((r) => r.getAttribute('data-state'))).toEqual([
      'accepted',
      'refused',
    ]);
    expect(rows[1]!.textContent).toContain("'.exe' is not an accepted extension.");
    expect(up.uploadToLink).toHaveBeenCalledTimes(2);
  });

  it('stops at a limit: the served refusal shows and the rest are marked not sent', async () => {
    up.uploadToLink.mockReset();
    up.uploadToLink.mockRejectedValue(
      new ApiError(413, '/x', { detail: 'This link takes no more photos.' }),
    );
    const el = mountUi(GuestUpload, {
      linkId: 'l1',
      view: linkView({ allow_upload: true, guest_name: 'Grandma' }),
      ondone: vi.fn(),
    });
    choose(el, [file('a.jpg'), file('b.jpg'), file('c.jpg')]);
    await vi.waitFor(() =>
      expect(
        [...el.querySelectorAll('[data-testid=guest-row]')].map((r) =>
          r.getAttribute('data-state'),
        ),
      ).toEqual(['refused', 'not-sent', 'not-sent']),
    );
    expect(up.uploadToLink).toHaveBeenCalledTimes(1);
    expect(q(el, 'guest-progress')!.textContent).toContain(
      'This link takes no more photos.',
    );
  });
});
