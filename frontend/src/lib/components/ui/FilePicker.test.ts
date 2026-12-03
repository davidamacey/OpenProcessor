import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import FilePicker from './FilePicker.svelte';

const file = (name: string) => new File(['x'], name, { type: 'text/plain' });

/** What the browser does when a person picks files: the input's list is set, then `change`. */
function pick(input: HTMLInputElement, files: File[]): void {
  Object.defineProperty(input, 'files', { value: files, configurable: true });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

function mountPicker(props: Record<string, unknown> = {}) {
  const onchange = vi.fn();
  const el = mountUi(FilePicker, {
    label: 'Calendar file (.ics)',
    accept: '.ics,text/calendar',
    testid: 'the-file',
    onchange,
    ...props,
  });
  const input = el.querySelector<HTMLInputElement>('input[type="file"]')!;
  return { el, input, onchange };
}

describe('FilePicker', () => {
  it('keeps the native file input, with its accept and testid, visually hidden but not removed from the page', () => {
    const { input } = mountPicker({ multiple: true, required: true });
    expect(input.getAttribute('data-testid')).toBe('the-file');
    expect(input.getAttribute('accept')).toBe('.ics,text/calendar');
    expect(input.multiple).toBe(true);
    expect(input.required).toBe(true);
    expect(input.classList).toContain('sr-only');
    expect(input.classList).not.toContain('hidden');
    expect(input.tabIndex).not.toBe(-1);
  });

  it('shows a styled button that is the input label, so a press opens the native picker', () => {
    const { el, input } = mountPicker({ buttonLabel: 'Choose a file' });
    const button = el.querySelector<HTMLLabelElement>(`label[for="${input.id}"]`)!;
    expect(button.textContent!.trim()).toBe('Choose a file');
    expect(button.classList).toContain('btn');
    expect(input.labels).toContain(button);
  });

  it('names the input by its field label and its button, and describes it by the chosen file', () => {
    const { el, input } = mountPicker();
    const name = input
      .getAttribute('aria-labelledby')!
      .split(' ')
      .map((id) => el.ownerDocument.getElementById(id)!.textContent!.trim())
      .join(' ');
    expect(name).toBe('Calendar file (.ics) Choose file');
    expect(
      el.ownerDocument.getElementById(input.getAttribute('aria-describedby')!)!
        .textContent,
    ).toBe('No file chosen');
  });

  it('a hidden label stays in the name for assistive tech', () => {
    const { el, input } = mountPicker({ hideLabel: true, buttonLabel: 'Upload files' });
    const labelled = input.getAttribute('aria-labelledby')!.split(' ');
    expect(labelled).toHaveLength(1);
    expect(el.ownerDocument.getElementById(labelled[0]!)!.textContent!.trim()).toBe(
      'Upload files',
    );
    expect(el.querySelector('.sr-only:not(input)')!.textContent).toBe(
      'Calendar file (.ics)',
    );
  });

  it('shows the name of the chosen file, and a count for several', () => {
    const { el, input, onchange } = mountPicker({ multiple: true });
    pick(input, [file('trip.ics')]);
    expect(el.querySelector('[data-testid="file-picker-name"]')!.textContent).toBe(
      'trip.ics',
    );
    expect(onchange).toHaveBeenLastCalledWith([
      expect.objectContaining({ name: 'trip.ics' }),
    ]);
    pick(input, [file('a.ics'), file('b.ics')]);
    expect(el.querySelector('[data-testid="file-picker-name"]')!.textContent).toBe(
      '2 files',
    );
    expect(onchange.mock.lastCall![0]).toHaveLength(2);
  });

  it('a cancelled pick that clears the list says so and reports no files', () => {
    const { el, input, onchange } = mountPicker();
    pick(input, [file('trip.ics')]);
    pick(input, []);
    expect(el.querySelector('[data-testid="file-picker-name"]')!.textContent).toBe(
      'No file chosen',
    );
    expect(onchange).toHaveBeenLastCalledWith([]);
  });

  it('stays out of the way while busy: the input is off and the button shows a spinner', () => {
    const { el, input } = mountPicker({ busy: true });
    expect(input.disabled).toBe(true);
    expect(el.querySelector('label svg.animate-spin')).not.toBeNull();
  });

  it('belongs to its form: the native input is inside the form and carries its name', () => {
    const form = document.createElement('form');
    document.body.appendChild(form);
    const el = mountUi(FilePicker, {
      label: 'Audio file',
      name: 'audio',
      onchange: vi.fn(),
    });
    form.appendChild(el);
    const input = form.querySelector<HTMLInputElement>('input[type="file"]')!;
    expect(input.form).toBe(form);
    expect(input.name).toBe('audio');
    form.remove();
  });
});
