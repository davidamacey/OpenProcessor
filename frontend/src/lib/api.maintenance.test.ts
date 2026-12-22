/**
 * A 503 whose body says `error: "maintenance"` (the restore's maintenance mode) is the served
 * state of the server, not a fault to retry: `apiFetch` hands the state to the maintenance
 * listener once and throws a typed error without another attempt.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiFetch, MaintenanceError, setMaintenanceListener } from '$lib/api';
import { apiErrorText } from '$lib/api_errors';
import type { MaintenanceState } from '$contracts/ts/libraryWire';

const STATE: MaintenanceState = {
  level: 'offline',
  reason: 'restore',
  run_id: '2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92',
  step: 3,
  steps_total: 11,
  label: 'Restoring your library',
  message: 'Your library is being put back. This page comes back by itself.',
  since: '2026-11-30T03:12:00Z',
};

const maintenanceResponse = (init: ResponseInit = {}) =>
  new Response(
    JSON.stringify({ detail: STATE.message, error: 'maintenance', maintenance: STATE }),
    { status: 503, headers: { 'Retry-After': '5', ...init.headers } },
  );

let seen: MaintenanceState[] = [];

beforeEach(() => {
  seen = [];
  setMaintenanceListener((state) => seen.push(state));
});

afterEach(() => {
  setMaintenanceListener(null);
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('apiFetch during maintenance', () => {
  it('hands the served state to the listener and does not retry a read', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => maintenanceResponse());
    vi.stubGlobal('fetch', fetchMock);

    const p = apiFetch<unknown>('/x');
    p.catch(() => {});
    await vi.advanceTimersByTimeAsync(20_000);

    await expect(p).rejects.toBeInstanceOf(MaintenanceError);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(seen).toEqual([STATE]);
  });

  it('carries the served sentence as the error text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => maintenanceResponse()),
    );
    const err = await apiFetch<unknown>('/x', { method: 'POST' }).catch(
      (e: unknown) => e,
    );
    expect(err).toBeInstanceOf(MaintenanceError);
    expect((err as MaintenanceError).state).toEqual(STATE);
    expect(apiErrorText(err)).toBe(STATE.message);
  });

  it('still retries an ordinary 503 as before', async () => {
    vi.useFakeTimers();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: 'The frame engine is unavailable' }), {
          status: 503,
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      );
    vi.stubGlobal('fetch', fetchMock);

    const p = apiFetch<{ ok: boolean }>('/x');
    await vi.advanceTimersByTimeAsync(10_000);

    await expect(p).resolves.toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(seen).toEqual([]);
  });

  it('does not take a 503 with a malformed maintenance body for the served state', async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(
      async () =>
        new Response(
          JSON.stringify({ detail: 'x', error: 'maintenance', maintenance: 7 }),
          {
            status: 503,
          },
        ),
    );
    vi.stubGlobal('fetch', fetchMock);

    const p = apiFetch<unknown>('/x');
    p.catch(() => {});
    await vi.advanceTimersByTimeAsync(10_000);

    await expect(p).rejects.not.toBeInstanceOf(MaintenanceError);
    expect(fetchMock).toHaveBeenCalledTimes(4);
    expect(seen).toEqual([]);
  });
});
