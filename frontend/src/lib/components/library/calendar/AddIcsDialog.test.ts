import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import AddIcsDialog from './AddIcsDialog.svelte';

const addIcsFile = vi.fn();
vi.mock('$lib/api_libraryCalendar', () => ({
  addIcsFile: (...a: unknown[]) => addIcsFile(...a),
  addIcsLink: vi.fn(),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => addIcsFile.mockReset());

describe('AddIcsDialog file field', () => {
  it('uses the kit file picker: the same input, accept and test id, a labelled button, and a chosen name', () => {
    mountUi(AddIcsDialog, { onclose: vi.fn(), onadded: vi.fn() });
    const input = document.querySelector<HTMLInputElement>('[data-testid="ics-file"]')!;
    expect(input.getAttribute('accept')).toBe('.ics,text/calendar');
    expect(input.classList).toContain('sr-only');
    expect(document.querySelector(`label[for="${input.id}"]`)).not.toBeNull();
    expect(document.body.textContent).toContain('Calendar file (.ics)');
    expect(document.body.textContent).toContain('No file chosen');
  });

  it('adding stays off until a file is chosen, then sends that file', async () => {
    addIcsFile.mockResolvedValue({ display_name: 'Trip' });
    const onadded = vi.fn();
    mountUi(AddIcsDialog, { onclose: vi.fn(), onadded });
    const add = document.querySelector<HTMLButtonElement>('[data-testid="ics-add"]')!;
    expect(add.disabled).toBe(true);
    const input = document.querySelector<HTMLInputElement>('[data-testid="ics-file"]')!;
    const file = new File(['BEGIN:VCALENDAR'], 'trip.ics');
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(add.disabled).toBe(false);
    expect(document.body.textContent).toContain('trip.ics');
    add.click();
    await settle();
    expect(addIcsFile).toHaveBeenCalledWith(file);
    expect(onadded).toHaveBeenCalled();
  });
});
