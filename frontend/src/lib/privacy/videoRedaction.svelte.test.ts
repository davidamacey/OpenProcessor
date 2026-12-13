import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { createVideoRedaction } from './videoRedaction.svelte';
import type { RedactSpan, VideoRedaction } from '$contracts/ts/libraryWire';

const span = (t0_s: number): RedactSpan => ({
  kind: 'face',
  style: 'blur',
  t0_s,
  t1_s: t0_s + 2,
  box: [0.1, 0.1, 0.2, 0.2],
});
const page = (over: Partial<VideoRedaction> = {}): VideoRedaction => ({
  interval_s: 2,
  spans: [],
  pending: false,
  next_from_s: null,
  ...over,
});

describe('the redaction of one video', () => {
  it('reads every page, following next_from_s, before it is ready', async () => {
    const get = vi
      .fn()
      .mockResolvedValueOnce(page({ spans: [span(0)], next_from_s: 1800 }))
      .mockResolvedValueOnce(page({ spans: [span(1800)], next_from_s: null }));
    const ctl = createVideoRedaction('v1', { get });
    expect(ctl.status).toBe('loading');
    await ctl.load();
    expect(get.mock.calls.map((c) => c[1])).toEqual([0, 1800]);
    expect(ctl.status).toBe('ready');
    expect(ctl.spans.map((s) => s.t0_s)).toEqual([0, 1800]);
  });

  it('is ready with no spans when nothing is covered', async () => {
    const ctl = createVideoRedaction('v1', { get: vi.fn().mockResolvedValue(page()) });
    await ctl.load();
    expect(ctl.status).toBe('ready');
    expect(ctl.spans).toEqual([]);
  });

  it('is pending, with no spans, while the server says the boxes are not all there', async () => {
    const ctl = createVideoRedaction('v1', {
      get: vi.fn().mockResolvedValue(page({ pending: true, spans: [span(0)] })),
    });
    await ctl.load();
    expect(ctl.status).toBe('pending');
    expect(ctl.spans).toEqual([]);
  });

  it('fails closed on a failed read, with the served sentence, and can be tried again', async () => {
    const get = vi
      .fn()
      .mockRejectedValueOnce(new ApiError(503, '/x', { detail: 'Busy.' }))
      .mockResolvedValueOnce(page({ spans: [span(0)] }));
    const ctl = createVideoRedaction('v1', { get });
    await ctl.load();
    expect(ctl.status).toBe('failed');
    expect(ctl.error).toBe('Busy.');
    await ctl.load();
    expect(ctl.status).toBe('ready');
    expect(ctl.error).toBeNull();
  });

  it('refuses a page that does not move forward instead of reading for ever', async () => {
    const get = vi.fn().mockResolvedValue(page({ next_from_s: 0 }));
    const ctl = createVideoRedaction('v1', { get });
    await ctl.load();
    expect(ctl.status).toBe('failed');
    expect(get).toHaveBeenCalledTimes(1);
  });
});
