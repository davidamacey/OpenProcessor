import { describe, expect, it, vi } from 'vitest';
import type { Memory } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MemoryChapters from './MemoryChapters.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

describe('MemoryChapters', () => {
  it('shows each reason as a label over its value, so a narrow column keeps the value readable', () => {
    const el = mountUi(MemoryChapters, {
      memory: {
        chapters: [],
        meanings: [],
        reasons: [{ label: 'Why', value: 'Made from an event: a busy day' }],
      } as unknown as Memory,
    });
    const list = el.querySelector('[data-testid="memory-reasons"]')!;
    expect(list.className).not.toContain('grid-cols');
    const pair = list.querySelector('dt')!.parentElement!;
    expect(pair.querySelector('dt')!.textContent).toBe('Why');
    expect(pair.querySelector('dd')!.textContent).toBe('Made from an event: a busy day');
  });
});
