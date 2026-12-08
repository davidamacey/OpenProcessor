import { describe, expect, it } from 'vitest';
import type { MusicTrack } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MusicPicker from './MusicPicker.svelte';

const track = (id: string, mood: MusicTrack['mood']): MusicTrack =>
  ({
    track_id: id,
    title: id,
    artist: 'A. Artist',
    mood,
    duration_s: 142,
  }) as MusicTrack;

describe('MusicPicker', () => {
  it('leaves the mood out of a track that has none instead of saying "No mood"', () => {
    const el = mountUi(MusicPicker, {
      tracks: [track('dawn', 'calm'), track('movie', null)],
      suggestedId: null,
      value: null,
      onchange: () => {},
    });
    const lines = [...el.querySelectorAll('label')].map((l) =>
      l.textContent!.replace(/\s+/g, ' '),
    );
    expect(lines.find((l) => l.includes('dawn'))).toContain('Calm, 2m 22s');
    const movie = lines.find((l) => l.includes('movie'))!;
    expect(movie).toContain('2m 22s');
    expect(movie).not.toContain('No mood');
    expect(movie).not.toMatch(/None|Calm/);
  });
});
