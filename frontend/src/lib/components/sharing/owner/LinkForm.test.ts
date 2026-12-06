import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({ createLink: vi.fn() }));
import { ApiError } from '$lib/api_errors';
import { createLink } from '$lib/api_sharing';
import LinkForm from '$lib/components/sharing/owner/LinkForm.svelte';
import { mountUi } from '$lib/test/mountUi';
import { linkCreated, shareChoices } from '$lib/test/fixtures/sharing';

afterEach(() => vi.mocked(createLink).mockReset());

const q = <T extends HTMLElement>(id: string) =>
  document.querySelector<T>(`[data-testid=${id}]`);
function type(id: string, value: string) {
  const el = q<HTMLInputElement>(id)!;
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}
const submit = async () => {
  q<HTMLButtonElement>('link-make')!.click();
  await vi.waitFor(() => expect(createLink).toHaveBeenCalled());
};

function open(choices = shareChoices(), oncreated = vi.fn()) {
  mountUi(LinkForm, { choices, albumId: 'a1', oncreated, oncancel: () => {} });
  return oncreated;
}

describe('LinkForm', () => {
  it('starts from the served defaults and sends them', async () => {
    vi.mocked(createLink).mockResolvedValue(linkCreated());
    const oncreated = open();
    expect(q<HTMLSelectElement>('link-expiry')!.value).toBe('30');
    await submit();
    expect(createLink).toHaveBeenCalledWith(
      expect.objectContaining({
        target: 'album',
        album_id: 'a1',
        expires_in_days: 30,
        details: 'coarse',
        allow_download: true,
        allow_upload: false,
        password: null,
        slug: null,
        upload_max_files: null,
      }),
    );
    await vi.waitFor(() => expect(oncreated).toHaveBeenCalledOnce());
  });

  it('leaves plate text out of a link unless the switch is turned on', async () => {
    vi.mocked(createLink).mockResolvedValue(linkCreated());
    open();
    expect(q<HTMLInputElement>('link-plate-text')!.checked).toBe(false);
    await submit();
    expect(createLink).toHaveBeenLastCalledWith(
      expect.objectContaining({ include_plate_text: false }),
    );
    q<HTMLInputElement>('link-plate-text')!.click();
    flushSync();
    await submit();
    expect(createLink).toHaveBeenLastCalledWith(
      expect.objectContaining({ include_plate_text: true }),
    );
  });

  it('offers a custom address only once there is a password', () => {
    open();
    expect(q('link-slug')).toBeNull();
    type('link-password', 'an example passphrase');
    expect(q('link-slug')).not.toBeNull();
  });

  it('shows and hides the password with the toggle', () => {
    open();
    const field = q<HTMLInputElement>('link-password')!;
    expect(field.type).toBe('password');
    q<HTMLButtonElement>('link-password-toggle')!.click();
    flushSync();
    expect(field.type).toBe('text');
  });

  it('turns a refused details choice off and keeps its reason as the tooltip', () => {
    const choices = shareChoices();
    choices.details[0] = {
      ...choices.details[0]!,
      allowed: false,
      reason: 'Your library keeps places private.',
    };
    open(choices);
    const keep = [...document.querySelectorAll<HTMLButtonElement>('[role=radio]')].find(
      (b) => b.textContent?.trim() === 'Everything',
    )!;
    expect(keep.disabled).toBe(true);
    expect(keep.title).toBe('Your library keeps places private.');
  });

  it('sends the upload limits in bytes and the served files default', async () => {
    vi.mocked(createLink).mockResolvedValue(linkCreated());
    open();
    q<HTMLInputElement>('link-upload')!.click();
    flushSync();
    expect(q<HTMLInputElement>('link-max-files')!.value).toBe('200');
    type('link-max-gb', '1');
    await submit();
    expect(createLink).toHaveBeenCalledWith(
      expect.objectContaining({
        allow_upload: true,
        upload_max_files: 200,
        upload_max_bytes: 1024 ** 3,
      }),
    );
  });

  it('shows the served refusal, such as an address already taken', async () => {
    vi.mocked(createLink).mockRejectedValue(
      new ApiError(422, '/x', {
        detail: { error: 'share_slug_taken', message: 'That address is taken.' },
      }),
    );
    const oncreated = open();
    await submit();
    await vi.waitFor(() =>
      expect(q('link-error')?.textContent).toContain('That address is taken.'),
    );
    expect(oncreated).not.toHaveBeenCalled();
  });

  it('cannot make a link while no public address is set, and says why', () => {
    open(
      shareChoices({
        public_url: null,
        public_url_state: 'missing',
        public_url_sentence: 'Set a public address first.',
      }),
    );
    expect(q('link-public-url')?.textContent).toContain('Set a public address first.');
    expect(q<HTMLButtonElement>('link-make')!.getAttribute('aria-disabled')).toBe('true');
  });
});
