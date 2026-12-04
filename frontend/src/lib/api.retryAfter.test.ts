/**
 * A refusal's served `Retry-After` (seconds) is kept on its `ApiError`, so a screen can say how
 * long a lock lasts (a link's password lock answers 429 with it).
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '$lib/api';
import { ApiError } from '$lib/api_errors';

function answer(status: number, headers: Record<string, string>): void {
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(JSON.stringify({ detail: 'Too many tries.' }), {
          status,
          headers: { 'content-type': 'application/json', ...headers },
        }),
    ),
  );
}

async function refusal(): Promise<ApiError> {
  try {
    await apiFetch('/curation/s/x/password', { method: 'POST' });
  } catch (e) {
    return e as ApiError;
  }
  throw new Error('expected a refusal');
}

describe('Retry-After on a refused request', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('keeps the seconds of a 429', async () => {
    answer(429, { 'Retry-After': '900' });
    expect((await refusal()).retryAfterSeconds).toBe(900);
  });

  it('is null when the header is absent or not a whole number of seconds', async () => {
    answer(429, {});
    expect((await refusal()).retryAfterSeconds).toBeNull();
    answer(429, { 'Retry-After': 'Wed, 21 Oct 2026 07:28:00 GMT' });
    expect((await refusal()).retryAfterSeconds).toBeNull();
  });
});
