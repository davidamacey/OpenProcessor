import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import MemoryPlayer from './MemoryPlayer.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const timeline = {
  version: 1,
  preset: 'landscape_1080p',
  fps: 30,
  music: null,
  title_card: { title: 'Lisbon', subtitle: null, duration_s: 3 },
  end_card: null,
  items: [
    {
      image_id: 'p1',
      start_s: 0,
      duration_s: 3,
      transition: 'cut',
      transition_s: 0,
      motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1] },
      chapter_title: null,
      caption: null,
    },
  ],
};

describe('MemoryPlayer', () => {
  it("Play preview on the stage is a plain button: Make video is the page's one filled act", () => {
    const el = mountUi(MemoryPlayer, {
      timeline,
      previewUrls: {},
      aspects: new Map(),
      alts: new Map(),
      musicLabel: null,
    });
    const start = el.querySelector('[data-testid="player-start"]')!;
    expect(start.textContent).toContain('Play preview');
    expect(el.querySelector('.btn-primary')).toBeNull();
  });
});
