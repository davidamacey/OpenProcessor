import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import type { PrintText } from '$contracts/ts/libraryWire';
import TextEditor from './TextEditor.svelte';

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const text = (id: string, role: string, over: Partial<PrintText> = {}): PrintText => ({
  text_id: id,
  role,
  text: 'Alfama at dusk',
  box_mm: [0, 0, 10, 10],
  size_pt: 10,
  min_size_pt: 8,
  font: 'sans',
  align: 'left',
  colour: '#000000',
  editable: true,
  max_chars: 80,
  ...over,
});
const type = (el: HTMLTextAreaElement, value: string) => {
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
};
const field = () =>
  document.querySelector<HTMLTextAreaElement>('[data-testid="text-field"]')!;
const save = () =>
  document.querySelector<HTMLButtonElement>('[data-testid="text-save"]')!;

describe('TextEditor', () => {
  it('lists only the texts the server marks editable, each limited to its served length', () => {
    mountUi(TextEditor, {
      texts: [
        text('t1', 'caption'),
        text('t2', 'page_number', { editable: false, text: '3' }),
        text('t3', 'title', { max_chars: 40, text: 'Lisbon' }),
      ],
      save: vi.fn(),
    });
    const fields = [
      ...document.querySelectorAll<HTMLTextAreaElement>('[data-testid="text-field"]'),
    ];
    expect(fields.map((f) => f.maxLength)).toEqual([80, 40]);
    expect(document.body.textContent).toContain('Caption');
    expect(document.body.textContent).toContain('Title');
    expect(document.body.textContent).not.toContain('Page number');
  });

  it('counts the characters against the served limit', () => {
    mountUi(TextEditor, { texts: [text('t1', 'caption')], save: vi.fn() });
    expect(document.querySelector('[data-testid="text-count"]')!.textContent).toBe(
      '14 of 80',
    );
    type(field(), 'Alfama');
    expect(document.querySelector('[data-testid="text-count"]')!.textContent).toBe(
      '6 of 80',
    );
  });

  it('saves a changed text and only then', async () => {
    const onsave = vi.fn().mockResolvedValue(null);
    mountUi(TextEditor, { texts: [text('t1', 'caption')], save: onsave });
    expect(save().getAttribute('aria-disabled')).toBe('true');
    type(field(), 'Alfama at night');
    save().click();
    await settle();
    expect(onsave).toHaveBeenCalledExactlyOnceWith('t1', 'Alfama at night');
  });

  it("shows the server's sentence under the text it refused", async () => {
    mountUi(TextEditor, {
      texts: [text('t1', 'caption')],
      save: vi.fn().mockResolvedValue('That caption is too long.'),
    });
    type(field(), 'x');
    save().click();
    await settle();
    expect(document.querySelector('[data-testid="text-error"]')!.textContent).toContain(
      'That caption is too long.',
    );
  });

  it('draws nothing for a page with no editable text', () => {
    const root = mountUi(TextEditor, {
      texts: [text('t1', 'page_number', { editable: false })],
      save: vi.fn(),
    });
    expect(root.querySelector('[data-testid="text-editor"]')).toBeNull();
  });
});
