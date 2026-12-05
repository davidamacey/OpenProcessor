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
        why: [],
        about: [],
        reasons: [{ label: 'Why', value: 'Made from an event: a busy day' }],
      } as unknown as Memory,
    });
    const list = el.querySelector('[data-testid="memory-reasons"]')!;
    expect(list.className).not.toContain('grid-cols');
    const pair = list.querySelector('dt')!.parentElement!;
    expect(pair.querySelector('dt')!.textContent).toBe('Why');
    expect(pair.querySelector('dd')!.textContent).toBe('Made from an event: a busy day');
  });

  it('heads a chapter named like the memory "Photos", so the title is not printed again', () => {
    const el = mountUi(MemoryChapters, {
      memory: {
        title: 'New York City, United States, November 2023',
        chapters: [
          {
            idx: 0,
            title: 'New York City, United States, November 2023',
            caption: null,
            photos: [],
          },
          { idx: 1, title: 'Central Park', caption: null, photos: [] },
        ],
        meanings: [],
        why: [],
        about: [],
        reasons: [],
      } as unknown as Memory,
    });
    const text = el.textContent ?? '';
    expect(text).not.toContain('New York City');
    expect(text).toContain('Photos');
    expect(text).toContain('Central Park');
  });
});
