import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import TrackPreview from './TrackPreview.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const playMock = vi.fn();
const pauseMock = vi.fn();
const loadMock = vi.fn();
const fetchMock = vi.fn();

const audioAnswer = (status: number) =>
  status === 409
    ? new Response(
        JSON.stringify({
          detail: {
            error: 'playable_not_ready',
            message: 'the starter track is being fetched',
          },
        }),
        { status, headers: { 'content-type': 'application/json' } },
      )
    : new Response('x', { status, headers: { 'content-type': 'audio/mpeg' } });

beforeEach(() => {
  setScopedPrefix('/curation/projects/holiday');
  fetchMock.mockReset().mockImplementation(async () => audioAnswer(206));
  vi.stubGlobal('fetch', fetchMock);
  playMock.mockReset().mockResolvedValue(undefined);
  pauseMock.mockReset();
  HTMLMediaElement.prototype.play = playMock;
  HTMLMediaElement.prototype.pause = pauseMock;
  loadMock.mockReset();
  HTMLMediaElement.prototype.load = loadMock;
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  document.body.replaceChildren();
});

const settle = async () => {
  for (let i = 0; i < 40; i++) await Promise.resolve();
  flushSync();
};

const toasts = () => toastStore.toasts.map((t) => t.text);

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
    await settle();
    expect(button(el).getAttribute('aria-label')).toBe('Play First');
  });

  it('says a starter track is being fetched, then plays it once the route serves it', async () => {
    vi.useFakeTimers();
    playMock.mockRejectedValueOnce(new Error('no supported source'));
    fetchMock.mockImplementationOnce(async () => audioAnswer(409));
    const el = mountUi(TrackPreview, { trackId: 'a', title: 'Dawn' });
    button(el).click();
    await settle();
    expect(button(el).getAttribute('aria-label')).toBe('Fetching Dawn');
    expect(button(el).getAttribute('aria-busy')).toBe('true');
    expect(fetchMock.mock.calls[0]![1].headers.get('Range')).toBe('bytes=0-0');
    await vi.advanceTimersByTimeAsync(3000);
    await settle();
    expect(loadMock).toHaveBeenCalledTimes(1);
    expect(playMock).toHaveBeenCalledTimes(2);
    expect(button(el).getAttribute('aria-label')).toBe('Pause Dawn');
  });

  it('shows the served reason when nothing would fetch the track', async () => {
    const why = 'Slideshow videos are not installed.';
    playMock.mockRejectedValue(new Error('no supported source'));
    fetchMock.mockImplementation(
      async () =>
        new Response(JSON.stringify({ detail: { error: 'feature_off', message: why } }), {
          status: 409,
          headers: { 'content-type': 'application/json' },
        }),
    );
    const el = mountUi(TrackPreview, { trackId: 'a', title: 'Dawn' });
    button(el).click();
    await settle();
    expect(button(el).getAttribute('aria-label')).toBe('Play Dawn');
    expect(button(el).getAttribute('title')).toBe(why);
    expect(toasts()).toContain(why);
  });

  it('stops waiting for a fetch that does not end', async () => {
    vi.useFakeTimers();
    playMock.mockRejectedValue(new Error('no supported source'));
    fetchMock.mockImplementation(async () => audioAnswer(409));
    const el = mountUi(TrackPreview, { trackId: 'a', title: 'Dawn' });
    button(el).click();
    await settle();
    await vi.advanceTimersByTimeAsync(6 * 60_000);
    await settle();
    expect(button(el).getAttribute('aria-label')).toBe('Play Dawn');
    expect(button(el).getAttribute('title')).toContain('did not play');
    const asked = fetchMock.mock.calls.length;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(fetchMock.mock.calls.length).toBe(asked);
  });

  it('stops asking when another preview starts', async () => {
    vi.useFakeTimers();
    playMock.mockRejectedValueOnce(new Error('no supported source'));
    fetchMock.mockImplementation(async () => audioAnswer(409));
    const a = mountUi(TrackPreview, { trackId: 'a', title: 'First' });
    const b = mountUi(TrackPreview, { trackId: 'b', title: 'Second' });
    button(a).click();
    await settle();
    button(b).click();
    await settle();
    expect(button(a).getAttribute('aria-label')).toBe('Play First');
    await vi.advanceTimersByTimeAsync(10_000);
    const forFirst = fetchMock.mock.calls.filter(([url]) =>
      String(url).includes('/music/a/'),
    );
    expect(forFirst.length).toBe(1);
  });
});
