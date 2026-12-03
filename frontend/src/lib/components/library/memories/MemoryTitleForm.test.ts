import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Memory } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MemoryTitleForm from './MemoryTitleForm.svelte';

vi.mock('$lib/api_libraryMemories', () => ({ patchMemory: vi.fn() }));

const memory = {
  memory_id: 'm1',
  title: 'Lisbon',
  subtitle: null,
  revision: 2,
} as Memory;

function type(input: HTMLInputElement, text: string): void {
  input.value = text;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

describe('MemoryTitleForm', () => {
  it('Save title says why it is disabled, and what to do, until something changed', () => {
    const el = mountUi(MemoryTitleForm, { memory, onsaved: vi.fn() });
    const save = el.querySelector<HTMLButtonElement>('[data-testid="title-save"]')!;
    expect(save.getAttribute('aria-disabled')).toBe('true');
    expect(save.title).toBe('Change the title or the subtitle first.');
    const title = el.querySelector<HTMLInputElement>('[data-testid="memory-title"]')!;
    type(title, '  ');
    expect(save.title).toBe('Give the memory a title first.');
    type(title, 'Porto');
    expect(save.hasAttribute('aria-disabled')).toBe(false);
  });
});
