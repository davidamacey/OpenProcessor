import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import SourceSwitches from './SourceSwitches.svelte';

const source = (over: Record<string, unknown> = {}) => ({
  source_id: 's1',
  title: 'Family',
  enabled: true,
  time_zone: 'Europe/Lisbon',
  last_synced_at: null,
  auto_album_min_photos: null,
  auto_accept_min_score: null,
  default_auto_album_min_photos: 20,
  default_auto_accept_min_score: 0.85,
  trust: null,
  ...over,
});

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLInputElement & HTMLButtonElement>(`[data-testid="${id}"]`);

function render(
  src: Record<string, unknown>,
  onsave = vi.fn().mockResolvedValue(true),
  more = {},
) {
  const el = mountUi(SourceSwitches, { source: src, busy: false, onsave, ...more });
  return { el, onsave };
}

describe('SourceSwitches', () => {
  it('has both switches off and no number field while the limits are null, and says what each does', () => {
    const { el } = render(source());
    expect(q(el, 'switch-auto_album_min_photos')!.checked).toBe(false);
    expect(q(el, 'switch-auto_accept_min_score')!.checked).toBe(false);
    expect(q(el, 'limit-auto_album_min_photos')).toBeNull();
    expect(el.textContent).toContain('without asking');
  });

  it('turning a switch on shows its field at the served default and writes nothing until it is saved', async () => {
    const { el, onsave } = render(source({ default_auto_album_min_photos: 25 }));
    q(el, 'switch-auto_album_min_photos')!.click();
    await settle();
    expect(onsave).not.toHaveBeenCalled();
    const field = q(el, 'limit-auto_album_min_photos')!;
    expect(field.value).toBe('25');
    expect(q(el, 'limit-save-auto_album_min_photos')!.disabled).toBe(false);
    q(el, 'limit-save-auto_album_min_photos')!.click();
    await settle();
    expect(onsave).toHaveBeenCalledExactlyOnceWith({ auto_album_min_photos: 25 });
  });

  it('the accept limit starts at its served default and a typed number replaces it', async () => {
    const { el, onsave } = render(source());
    q(el, 'switch-auto_accept_min_score')!.click();
    await settle();
    const field = q(el, 'limit-auto_accept_min_score')!;
    expect(field.value).toBe('0.85');
    field.value = '0.9';
    field.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    q(el, 'limit-save-auto_accept_min_score')!.click();
    await settle();
    expect(onsave).toHaveBeenCalledExactlyOnceWith({ auto_accept_min_score: 0.9 });
  });

  it('refuses a score outside 0.5 to 1 and a part of a photo before writing', async () => {
    const { el } = render(source());
    q(el, 'switch-auto_accept_min_score')!.click();
    await settle();
    const field = q(el, 'limit-auto_accept_min_score')!;
    for (const bad of ['0.2', '1.5', 'x']) {
      field.value = bad;
      field.dispatchEvent(new Event('input', { bubbles: true }));
      await settle();
      expect(q(el, 'limit-save-auto_accept_min_score')!.disabled).toBe(true);
    }
    q(el, 'switch-auto_album_min_photos')!.click();
    await settle();
    const photos = q(el, 'limit-auto_album_min_photos')!;
    photos.value = '2.5';
    photos.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    expect(q(el, 'limit-save-auto_album_min_photos')!.disabled).toBe(true);
  });

  it('shows a saved limit with its switch on, and turning it off writes null', async () => {
    const { el, onsave } = render(source({ auto_accept_min_score: 0.9 }));
    expect(q(el, 'switch-auto_accept_min_score')!.checked).toBe(true);
    expect(q(el, 'limit-auto_accept_min_score')!.value).toBe('0.9');
    q(el, 'switch-auto_accept_min_score')!.click();
    await settle();
    expect(onsave).toHaveBeenCalledExactlyOnceWith({ auto_accept_min_score: null });
  });

  it('opens the accept limit when the trust offer was taken', async () => {
    const { el, onsave } = render(source(), undefined, { wantScore: true });
    await settle();
    expect(q(el, 'limit-auto_accept_min_score')).not.toBeNull();
    expect(onsave).not.toHaveBeenCalled();
  });

  it('disables every control while a write is on its way', () => {
    const el = mountUi(SourceSwitches, {
      source: source({ auto_album_min_photos: 8 }),
      busy: true,
      onsave: vi.fn(),
    });
    expect(q(el, 'switch-auto_album_min_photos')!.disabled).toBe(true);
    expect(q(el, 'limit-auto_album_min_photos')!.disabled).toBe(true);
  });
});
