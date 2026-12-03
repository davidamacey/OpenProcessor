import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import BirthDateDialog from '$lib/components/library/people/BirthDateDialog.svelte';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  document.body.textContent = '';
});

const q = <T extends HTMLElement>(id: string) =>
  document.querySelector<T>(`[data-testid="${id}"]`);

function type(id: string, value: string): void {
  const el = q<HTMLInputElement | HTMLSelectElement>(id)!;
  el.value = value;
  el.dispatchEvent(
    new Event(el instanceof HTMLSelectElement ? 'change' : 'input', { bubbles: true }),
  );
  flushSync();
}

describe('BirthDateDialog', () => {
  it('cannot save before a day and a month are given, and sends no year as null', async () => {
    const onsave = vi.fn().mockResolvedValue({ ok: true });
    const onclose = vi.fn();
    mountUi(BirthDateDialog, { birth: null, onsave, onclose });
    const save = q<HTMLButtonElement>('birth-save')!;
    expect(save.getAttribute('aria-disabled')).toBe('true');
    expect(save.title).toBe('Enter a day and choose a month first.');
    expect(q('birth-remove')).toBeNull();
    type('birth-day', '29');
    type('birth-month', '2');
    q<HTMLButtonElement>('birth-save')!.click();
    await vi.waitFor(() => expect(onclose).toHaveBeenCalled());
    expect(onsave).toHaveBeenCalledWith({ day: 29, month: 2, year: null });
  });

  it('shows the served refusal and stays open', async () => {
    const onsave = vi
      .fn()
      .mockResolvedValue({ ok: false, error: 'February has no 30th.' });
    const onclose = vi.fn();
    mountUi(BirthDateDialog, { birth: null, onsave, onclose });
    type('birth-day', '30');
    type('birth-month', '2');
    q<HTMLButtonElement>('birth-save')!.click();
    await vi.waitFor(() =>
      expect(q('birth-error')?.textContent).toContain('February has no 30th.'),
    );
    expect(onclose).not.toHaveBeenCalled();
  });

  it('removes a date with all fields null', async () => {
    const onsave = vi.fn().mockResolvedValue({ ok: true });
    mountUi(BirthDateDialog, {
      birth: { day: 5, month: 6, year: 2000 },
      onsave,
      onclose: vi.fn(),
    });
    q<HTMLButtonElement>('birth-remove')!.click();
    await vi.waitFor(() => expect(onsave).toHaveBeenCalledWith(null));
  });

  it('hints the day and year format, and marks the fields when the server refuses', async () => {
    const onsave = vi
      .fn()
      .mockResolvedValue({ ok: false, error: 'February has no 30th.' });
    mountUi(BirthDateDialog, { birth: null, onsave, onclose: vi.fn() });
    expect(q<HTMLInputElement>('birth-day')!.placeholder).toBe('DD');
    expect(q<HTMLInputElement>('birth-year')!.placeholder).toBe('YYYY');
    expect(q('birth-day')!.getAttribute('aria-invalid')).toBeNull();
    type('birth-day', '30');
    type('birth-month', '2');
    q<HTMLButtonElement>('birth-save')!.click();
    await vi.waitFor(() => expect(q('birth-error')).not.toBeNull());
    for (const id of ['birth-day', 'birth-year']) {
      expect(q(id)!.getAttribute('aria-invalid')).toBe('true');
      expect(q(id)!.getAttribute('aria-describedby')).toBe('birth-error');
    }
    expect(q('birth-error')!.id).toBe('birth-error');
  });
});
