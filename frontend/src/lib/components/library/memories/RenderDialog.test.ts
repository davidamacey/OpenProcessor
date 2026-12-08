import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { pollWhile } from '$lib/jobs/followJob';
import RenderDialog from './RenderDialog.svelte';

const done = vi.hoisted(() => ({
  render_id: 'r1',
  status: 'done',
  file_url: '/files/r1.mp4',
  duration_s: 19,
  size_bytes: 4_600_000,
}));
vi.mock('$lib/api_libraryMemories', () => ({
  startRender: vi.fn().mockResolvedValue({ render_id: 'r1' }),
  getRender: vi.fn(),
}));
vi.mock('$lib/jobs/followJob', () => ({ pollWhile: vi.fn().mockResolvedValue(done) }));
vi.mock('$components/ui/VideoPlayer.svelte', () => ({ default: () => {} }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = (id: string) => document.querySelector(`[data-testid="${id}"]`);

describe('RenderDialog', () => {
  it('when the video is ready: titled Your video, Download is the one filled button, Close is plain', async () => {
    mountUi(RenderDialog, {
      memoryId: 'm1',
      title: 'Lisbon',
      preset: 'landscape_1080p',
      onclose: vi.fn(),
    });
    expect(document.querySelector('h2')!.textContent).toBe('Make a video');
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    await settle();
    expect(q('render-done')).not.toBeNull();
    expect(document.querySelector('h2')!.textContent).toBe('Your video');
    const filled = [...document.querySelectorAll('.btn-primary')];
    expect(filled.map((b) => b.getAttribute('data-testid'))).toEqual(['render-download']);
    const close = [...document.querySelectorAll('button')].find(
      (b) => b.textContent!.trim() === 'Close',
    )!;
    expect(close.className).not.toContain('btn-primary');
  });

  it('says a stale video is out of date, in a sentence, not as a status label with a colon', async () => {
    vi.mocked(pollWhile).mockResolvedValueOnce({ ...done, status: 'stale' } as never);
    mountUi(RenderDialog, {
      memoryId: 'm1',
      title: 'Lisbon',
      preset: 'landscape_1080p',
      onclose: vi.fn(),
    });
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    await settle();
    expect(q('render-stale')!.textContent!.replace(/\s+/g, ' ').trim()).toBe(
      'This video is out of date: a photo in it is no longer available. Make the video again to get a new one.',
    );
  });
});
