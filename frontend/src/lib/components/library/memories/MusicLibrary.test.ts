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
});
