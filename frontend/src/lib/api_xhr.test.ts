import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchWithProgress } from '$lib/api_xhr';
import { FakeXhr } from '$lib/test/fakeXhr';

function start(signal?: AbortSignal) {
  vi.stubGlobal('XMLHttpRequest', FakeXhr);
  const fractions: number[] = [];
  const response = fetchWithProgress(
    '/up',
    {
      method: 'POST',
      body: 'bytes',
      headers: { Accept: 'application/json' },
      signal: signal ?? null,
    },
    (f) => fractions.push(f),
  );
  return { response, fractions, xhr: FakeXhr.last };
}

afterEach(() => vi.unstubAllGlobals());

describe('fetchWithProgress', () => {
  it('sends the request and reports how much of the body has gone', async () => {
    const { response, fractions, xhr } = start();
    expect(xhr.opened).toEqual(['POST', '/up']);
    expect(xhr.sent).toBe('bytes');
    expect(xhr.headers).toEqual({ accept: 'application/json' });
    xhr.progress(1, 4);
    xhr.answer(200, '{"ok":true}');
    const res = await response;
    expect(fractions).toEqual([0.25]);
    expect(await res.json()).toEqual({ ok: true });
  });

  it('answers a refusal as fetch does, with its status, headers and body', async () => {
    const { response, xhr } = start();
    xhr.answer(503, '{"detail":"busy"}');
    const res = await response;
    expect([res.ok, res.status, res.headers.get('retry-after')]).toEqual([
      false,
      503,
      '7',
    ]);
    expect(await res.json()).toEqual({ detail: 'busy' });
  });

  it('rejects with a TypeError when no answer arrived', async () => {
    const { response, xhr } = start();
    xhr.onerror!();
    await expect(response).rejects.toBeInstanceOf(TypeError);
  });

  it('stops the request on abort and rejects with the reason', async () => {
    const ctl = new AbortController();
    const { response } = start(ctl.signal);
    ctl.abort();
    await expect(response).rejects.toMatchObject({ name: 'AbortError' });
  });
});
