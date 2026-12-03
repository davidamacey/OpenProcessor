import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import NoteBox from './NoteBox.svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';

function render(over: Record<string, unknown> = {}) {
  const onsave = vi.fn().mockResolvedValue(true);
  const el = mountUi(NoteBox, { value: 'Grandma came', onsave, ...over });
  const area = el.querySelector<HTMLTextAreaElement>('[data-testid="note-text"]')!;
  return { el, onsave, area };
}

function type(area: HTMLTextAreaElement, text: string): void {
  area.value = text;
  area.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

const settle = () => new Promise((r) => setTimeout(r, 0));

beforeEach(() => {
  toastStore.toasts = [];
});

describe('NoteBox refusal', () => {
  const stale = () =>
    new ApiError(409, '/x', {
      detail: 'The event changed since you opened it. Reload and try again.',
    });

  it('offers Reload beside a refusal that says the note changed, and Reload reads again', async () => {
    const onreload = vi.fn();
    const { el, area } = render({ onsave: vi.fn().mockRejectedValue(stale()), onreload });
    type(area, 'New');
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(el.querySelector('[data-testid="note-error"]')!.textContent).toContain(
      'Reload and try again',
    );
    el.querySelector<HTMLButtonElement>('[data-testid="note-reload"]')!.click();
    expect(onreload).toHaveBeenCalledOnce();
  });

  it('offers no Reload for another refusal, or when the screen cannot reload', async () => {
    const other = render({
      onsave: vi.fn().mockRejectedValue(new ApiError(422, '/x', { detail: 'Too long.' })),
      onreload: vi.fn(),
    });
    type(other.area, 'New');
    other.area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(other.el.querySelector('[data-testid="note-reload"]')).toBeNull();
    const none = render({ onsave: vi.fn().mockRejectedValue(stale()) });
    type(none.area, 'New');
    none.area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(none.el.querySelector('[data-testid="note-reload"]')).toBeNull();
  });
});

describe('NoteBox', () => {
  it('shows the stored note under its label and the help line', () => {
    const { el, area } = render({ help: 'Only you can see this' });
    expect(area.value).toBe('Grandma came');
    expect(el.querySelector('label')!.textContent).toBe('Note');
    expect(el.textContent).toContain('Only you can see this');
  });

  it('a help line of the caller keeps the line that says when the note saves', () => {
    const { el } = render({ help: 'Only you can see this' });
    const help = el.querySelector('[id$="-help"]')!.textContent!;
    expect(help).toContain('Only you can see this');
    expect(help).toContain('Saved when you leave the field');
    expect(help).toContain('Ctrl+Enter');
  });

  it('sets its label at the body size beside the body-size text area, and its help at meta', () => {
    const { el } = render({ help: 'Only you can see this' });
    const label = el.querySelector('label')!;
    expect(label.classList).toContain('text-body');
    expect(label.classList).not.toContain('text-meta');
    expect(el.querySelector('[id$="-help"]')!.classList).toContain('text-meta');
  });

  it('saves the trimmed text when the field is left, and offers Undo', async () => {
    const { area, onsave } = render();
    type(area, '  Grandma came, and Ana  ');
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(onsave).toHaveBeenCalledExactlyOnceWith('Grandma came, and Ana');
    expect(toastStore.toasts[0]!.text).toBe('Note saved');
    expect(toastStore.toasts[0]!.action!.label).toBe('Undo');
  });

  it('says Saving while the write is on its way and Saved after, until the next keystroke', async () => {
    let finish: (kept: boolean) => void = () => {};
    const onsave = vi.fn(() => new Promise<boolean>((r) => (finish = r)));
    const { el, area } = render({ onsave });
    const state = () =>
      el.querySelector('[data-testid="note-state"]')!.textContent!.trim();
    expect(state()).toBe('');
    type(area, 'A');
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(state()).toBe('Saving');
    finish(true);
    await settle();
    expect(state()).toBe('Saved');
    type(area, 'AB');
    expect(state()).toBe('');
  });

  it('saves on Ctrl+Enter and writes nothing when the text did not change', async () => {
    const { area, onsave } = render();
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(onsave).not.toHaveBeenCalled();
    type(area, 'New');
    area.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true }),
    );
    await settle();
    expect(onsave).toHaveBeenCalledExactlyOnceWith('New');
  });

  it('cannot be saved twice while a save is on its way', async () => {
    let finish: (kept: boolean) => void = () => {};
    const onsave = vi.fn(() => new Promise<boolean>((r) => (finish = r)));
    const { area } = render({ onsave });
    type(area, 'A');
    area.dispatchEvent(new FocusEvent('blur'));
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(onsave).toHaveBeenCalledTimes(1);
    finish(true);
    await settle();
  });

  it('Undo writes the text it replaced', async () => {
    const { area, onsave } = render();
    type(area, 'Changed');
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    toastStore.toasts[0]!.action!.run();
    await settle();
    expect(onsave).toHaveBeenLastCalledWith('Grandma came');
  });

  it('says a note was removed when it is emptied', async () => {
    const { area, onsave } = render();
    type(area, '   ');
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(onsave).toHaveBeenCalledWith('');
    expect(toastStore.toasts[0]!.text).toBe('Note removed');
  });

  it('shows the server sentence when the save is refused and keeps the text', async () => {
    const onsave = vi.fn().mockRejectedValue(new Error('This note is too long'));
    const { el, area } = render({ onsave });
    type(area, 'Edited');
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(el.querySelector('[data-testid="note-error"]')!.textContent).toContain(
      'This note is too long',
    );
    expect(area.value).toBe('Edited');
    expect(toastStore.toasts).toHaveLength(0);
  });

  it('shows the count only near the limit', () => {
    const near = render({ value: 'x'.repeat(1900), maxLength: 2000 });
    expect(near.el.querySelector('[data-testid="note-count"]')!.textContent!.trim()).toBe(
      '1,900 of 2,000',
    );
    const far = render({ value: 'short' });
    expect(far.el.querySelector('[data-testid="note-count"]')).toBeNull();
  });
});
