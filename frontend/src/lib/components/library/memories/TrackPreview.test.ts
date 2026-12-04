import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import TrackPreview from './TrackPreview.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const playMock = vi.fn();
const pauseMock = vi.fn();

beforeEach(() => {
  setScopedPrefix('/curation/projects/holiday');
  playMock.mockReset().mockResolvedValue(undefined);
  pauseMock.mockReset();
  HTMLMediaElement.prototype.play = playMock;
  HTMLMediaElement.prototype.pause = pauseMock;
});
afterEach(() => document.body.replaceChildren());

const button = (el: HTMLElement) =>
  el.querySelector<HTMLButtonElement>('[data-testid="track-preview"]')!;

describe('TrackPreview', () => {
  it('streams the served audio route and names its action', () => {
    const el = mountUi(TrackPreview, { trackId: 'abc', title: 'Dawn' });
    expect(el.querySelector('audio')!.getAttribute('src')).toContain(
      '/curation/projects/holiday/library/music/abc/audio',
    );
    expect(button(el).getAttribute('aria-label')).toBe('Play Dawn');
  });

  it('plays one track at a time: starting a second pauses the first', async () => {
    const a = mountUi(TrackPreview, { trackId: 'a', title: 'First' });
    const b = mountUi(TrackPreview, { trackId: 'b', title: 'Second' });
    button(a).click();
    await Promise.resolve();
    flushSync();
    expect(button(a).getAttribute('aria-label')).toBe('Pause First');
    button(b).click();
    await Promise.resolve();
    flushSync();
    expect(button(a).getAttribute('aria-label')).toBe('Play First');
    expect(button(b).getAttribute('aria-label')).toBe('Pause Second');
    expect(pauseMock).toHaveBeenCalled();
  });

  it('goes back to Play when the browser refuses to play', async () => {
    playMock.mockRejectedValue(new Error('not allowed'));
    const el = mountUi(TrackPreview, { trackId: 'a', title: 'First' });
    button(el).click();
    await Promise.resolve();
    await Promise.resolve();
    flushSync();
    expect(button(el).getAttribute('aria-label')).toBe('Play First');
  });
});
