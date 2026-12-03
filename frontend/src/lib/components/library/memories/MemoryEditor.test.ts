import { describe, expect, it, vi } from 'vitest';
import type { Memory, MemoryTimeline, TimelineDocument } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MemoryEditor from './MemoryEditor.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_libraryMemories', () => ({
  getSuggestedMusic: vi.fn().mockResolvedValue({ track: null }),
  putTimeline: vi.fn(),
  patchMemory: vi.fn(),
}));

const doc = (music: string | null) =>
  ({
    version: 1,
    preset: 'landscape_1080p',
    fps: 30,
    music: music ? { track_id: music } : null,
    title_card: null,
    end_card: null,
    items: [],
  }) as unknown as TimelineDocument;

function mount(draft: TimelineDocument) {
  return mountUi(MemoryEditor, {
    memory: { memory_id: 'm1', title: 'Lisbon', subtitle: null, revision: 2 } as Memory,
    served: { timeline: doc(null), revision: 1 } as unknown as MemoryTimeline,
    draft,
    tracks: [],
    tracksError: null,
    photos: new Map(),
    ondraft: vi.fn(),
    onmemory: vi.fn(),
    onsaved: vi.fn(),
    onretrytracks: vi.fn(),
    onaddphotos: vi.fn(),
    onremovephoto: vi.fn(),
    locked: false,
  });
}

describe('MemoryEditor save bar', () => {
  it('sticks to the bottom and says what Save will write, or that there is nothing', () => {
    const clean = mount(doc(null));
    const bar = clean.querySelector('[data-testid="slideshow-bar"]')!;
    expect(bar.className).toContain('sticky');
    expect(
      clean.querySelector('[data-testid="slideshow-status"]')!.textContent,
    ).toContain('No changes');
    const save = clean.querySelector<HTMLButtonElement>(
      '[data-testid="slideshow-save"]',
    )!;
    expect(save.title).toBe('Change the photo order or the music first.');
    const dirty = mount(doc('t1'));
    expect(
      dirty.querySelector('[data-testid="slideshow-status"]')!.textContent,
    ).toContain('Save writes both');
    expect(
      dirty
        .querySelector('[data-testid="slideshow-save"]')!
        .hasAttribute('aria-disabled'),
    ).toBe(false);
  });
});

describe('MemoryEditor music', () => {
  it('links the Music page from the empty music line', () => {
    const el = mount(doc(null));
    const link = el.querySelector('[data-testid="music-empty"] a')!;
    expect(link.textContent).toBe('Music page');
    expect(link.getAttribute('href')).toContain('/library/music');
  });
});
