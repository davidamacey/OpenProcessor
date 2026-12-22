import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import MusicLibrary from './MusicLibrary.svelte';

const { listMusic, deleteMusic } = vi.hoisted(() => ({
  listMusic: vi.fn(),
  deleteMusic: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_libraryMemories', () => ({
  listMusic,
  deleteMusic,
  musicAudioUrl: (id: string) => `/audio/${id}`,
}));

const track = {
  track_id: 't1',
  title: 'Dawn',
  artist: 'A. Artist',
  licence: 'cc0',
  duration_s: 61,
  bpm: null,
  analysed: false,
  mood: 'calm',
};
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

afterEach(() => document.body.replaceChildren());

describe('MusicLibrary', () => {
  it('keeps play and delete apart and asks once before a track is deleted', async () => {
    listMusic.mockResolvedValue({ tracks: [track] });
    const el = mountUi(MusicLibrary, {});
    await settle();
    const acts = el.querySelector('[data-testid="track-acts"]')!;
    expect(acts.className).toContain('gap-6');
    const del = acts.querySelector<HTMLButtonElement>('[data-testid="delete-track"]')!;
    expect(acts.querySelector('[data-testid="track-preview"]')).not.toBeNull();
    del.click();
    await settle();
    expect(deleteMusic).not.toHaveBeenCalled();
    expect(document.body.textContent).toContain('Delete this track?');
  });

  it('says why a track has no analysis instead of "Not analyzed yet"', async () => {
    const why = 'Slideshow videos are not installed.';
    listMusic.mockResolvedValue({ tracks: [{ ...track, analysis_off: why }] });
    const el = mountUi(MusicLibrary, {});
    await settle();
    expect(el.textContent).toContain(why);
    expect(el.textContent).not.toContain('Not analyzed yet');
  });

  it('lists tracks as compact cards on a phone, with the facts on one line and no mood word for none', async () => {
    const real = window.matchMedia;
    window.matchMedia = ((q: string) => ({
      matches: q.includes('max-width'),
      media: q,
      addEventListener: () => {},
      removeEventListener: () => {},
    })) as unknown as typeof window.matchMedia;
    try {
      listMusic.mockResolvedValue({
        tracks: [track, { ...track, track_id: 't2', title: 'Home movie', mood: null }],
      });
      const el = mountUi(MusicLibrary, {});
      await settle();
      expect(el.querySelector('table')).toBeNull();
      const cards = [...el.querySelectorAll('[data-testid="music-cards"] li')];
      expect(cards).toHaveLength(2);
      expect(cards[0]!.textContent).toContain('Calm, 1m 01s, cc0');
      expect(cards[1]!.textContent).not.toMatch(/No mood|None/);
      expect(cards[1]!.querySelector('[data-testid="delete-track"]')).not.toBeNull();
    } finally {
      window.matchMedia = real;
    }
  });
});
