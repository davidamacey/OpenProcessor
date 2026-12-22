import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { pollWhile } from '$lib/jobs/followJob';
import { getRender, listMemoryRenders, startRender } from '$lib/api_libraryMemories';
import { getJob } from '$lib/api_jobs';
import type { MemoryRender } from '$contracts/ts/libraryWire';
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
  listMemoryRenders: vi.fn(),
}));
vi.mock('$lib/api_jobs', () => ({ getJob: vi.fn() }));
vi.mock('$lib/jobs/followJob', () => ({ pollWhile: vi.fn().mockResolvedValue(done) }));
vi.mock('$components/ui/VideoPlayer.svelte', () => ({ default: () => {} }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = (id: string) => document.querySelector(`[data-testid="${id}"]`);

const open = () =>
  mountUi(RenderDialog, {
    memoryId: 'm1',
    title: 'Lisbon',
    preset: 'landscape_1080p',
    onclose: vi.fn(),
  });

const made = (render_id: string, status: string) =>
  ({ ...done, render_id, status, preset: 'square_1080p', job_id: 'j1' }) as MemoryRender;
const held = (renders: MemoryRender[]) =>
  vi.mocked(listMemoryRenders).mockResolvedValue({ renders });

describe('RenderDialog', () => {
  beforeEach(() => {
    sessionStorage.clear();
    vi.mocked(pollWhile).mockClear();
    vi.mocked(listMemoryRenders).mockReset().mockResolvedValue({ renders: [] });
    vi.mocked(startRender).mockClear();
    vi.mocked(startRender).mockResolvedValue({ render_id: 'r1', job_id: 'j1' });
    document.body.innerHTML = '';
  });

  it('finds a video made on another device, whatever this tab knows', async () => {
    held([made('r3', 'failed'), made('r2', 'done'), made('r1', 'done')]);
    open();
    expect(q('render-start')!.getAttribute('aria-busy')).toBe('true');
    await settle();
    expect(q('render-done')).not.toBeNull();
    expect(listMemoryRenders).toHaveBeenCalledWith('m1', expect.anything());
    const read = vi.mocked(pollWhile).mock.calls[0]![0];
    await read(new AbortController().signal);
    expect(vi.mocked(getRender).mock.calls.at(-1)![0]).toBe('r2');
    expect(startRender).not.toHaveBeenCalled();
  });

  it('says when the videos of the memory could not be read, and still makes one', async () => {
    vi.mocked(listMemoryRenders).mockRejectedValueOnce(new Error('offline'));
    open();
    await settle();
    expect(document.body.textContent).toContain('Earlier videos could not be read');
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    expect(q('render-done')).not.toBeNull();
  });

  it('closed and opened again, it shows the same video without making another', async () => {
    const first = mount(RenderDialog, {
      target: document.body,
      props: {
        memoryId: 'm1',
        title: 'Lisbon',
        preset: 'landscape_1080p',
        onclose: vi.fn(),
      },
    });
    await settle();
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    void unmount(first);
    held([made('r1', 'done')]);
    open();
    await settle();
    expect(q('render-done')).not.toBeNull();
    expect(startRender).toHaveBeenCalledTimes(1);
  });

  it('offers a new video from the finished one', async () => {
    open();
    await settle();
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    (q('render-again') as HTMLButtonElement).click();
    flushSync();
    expect(q('render-start')).not.toBeNull();
  });

  it('says why a video was not made, from the job', async () => {
    vi.mocked(pollWhile).mockResolvedValueOnce({ ...done, status: 'failed' } as never);
    vi.mocked(getJob).mockResolvedValueOnce({
      error_message: 'rendering took too long',
    } as never);
    open();
    await settle();
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    await settle();
    expect(getJob).toHaveBeenCalledWith('j1', expect.anything());
    expect(q('render-failed')!.textContent).toContain('Rendering took too long.');
  });

  it('when the video is ready: titled Your video, Download is the one filled button, Close is plain', async () => {
    mountUi(RenderDialog, {
      memoryId: 'm1',
      title: 'Lisbon',
      preset: 'landscape_1080p',
      onclose: vi.fn(),
    });
    expect(document.querySelector('h2')!.textContent).toBe('Make a video');
    await settle();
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
    await settle();
    (q('render-start') as HTMLButtonElement).click();
    await settle();
    await settle();
    expect(q('render-stale')!.textContent!.replace(/\s+/g, ' ').trim()).toBe(
      'This video is out of date: a photo in it is no longer available. Make the video again to get a new one.',
    );
  });
});
