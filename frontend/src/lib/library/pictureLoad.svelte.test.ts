import { afterEach, describe, expect, it, vi } from 'vitest';
import { AUTO_RETRIES, PictureLoad } from '$lib/library/pictureLoad.svelte';

function reply(status: number, detail: unknown, retryAfter?: string): Response {
  return new Response(JSON.stringify({ detail }), {
    status,
    headers: retryAfter ? { 'Retry-After': retryAfter } : {},
  });
}

const BUSY = {
  error: 'image_engine_busy',
  message: 'The image engine is busy. Trying again shortly.',
};
const DOWN = {
  error: 'image_engine_unavailable',
  message: 'The image engine is not running.',
};

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('PictureLoad', () => {
  it('shows the served message of a typed error and waits for a manual retry', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(reply(503, DOWN, '5')));
    const load = new PictureLoad();
    await load.failed('/p.jpg');
    expect(load.failure?.message).toBe(DOWN.message);
    expect(load.failure?.code).toBe('image_engine_unavailable');
    const before = load.attempt;
    load.retry();
    expect(load.failure).toBeNull();
    expect(load.attempt).toBe(before + 1);
  });

  it('shows the served message of a 404 and a 409', async () => {
    for (const [status, detail] of [
      [404, { error: 'source_missing', message: 'The original is gone.' }],
      [409, { error: 'source_changed', message: 'The file changed on disk.' }],
    ] as const) {
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(reply(status, detail)));
      const load = new PictureLoad();
      await load.failed('/p.jpg');
      expect(load.failure?.message).toBe(detail.message);
    }
  });

  it('retries a busy engine after its Retry-After, a bounded number of times', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () => reply(503, BUSY, '2')),
    );
    const load = new PictureLoad();
    await load.failed('/p.jpg');
    expect(load.attempt).toBe(0);
    vi.advanceTimersByTime(1999);
    expect(load.attempt).toBe(0);
    vi.advanceTimersByTime(1);
    expect(load.attempt).toBe(1);
    for (let i = 1; i < AUTO_RETRIES; i++) {
      await load.failed('/p.jpg');
      vi.advanceTimersByTime(2000);
    }
    expect(load.attempt).toBe(AUTO_RETRIES);
    await load.failed('/p.jpg');
    vi.advanceTimersByTime(60_000);
    expect(load.attempt).toBe(AUTO_RETRIES);
    expect(load.failure?.message).toBe(BUSY.message);
  });

  it('retries a busy database after its Retry-After', async () => {
    vi.useFakeTimers();
    const body = { detail: 'The database is busy; retry shortly', code: 'database_busy' };
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(body), {
          status: 503,
          headers: { 'Retry-After': '2' },
        }),
      ),
    );
    const load = new PictureLoad();
    await load.failed('/p.jpg');
    expect(load.failure?.message).toBe(body.detail);
    vi.advanceTimersByTime(2000);
    expect(load.attempt).toBe(1);
  });

  it('says so when the server cannot be reached at all', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('network')));
    const load = new PictureLoad();
    await load.failed('/p.jpg');
    expect(load.failure?.message).toMatch(/could not be reached/);
  });

  it('reloads once at once when the picture is served by the time it is asked again', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('x', { status: 200 })));
    const load = new PictureLoad();
    await load.failed('/p.jpg');
    expect(load.attempt).toBe(1);
    expect(load.failure).toBeNull();
  });
});
