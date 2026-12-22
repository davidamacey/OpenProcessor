import { afterEach, describe, expect, it, vi } from 'vitest';
import { healthNotice, healthStore } from './health.svelte';
import {
  REGION_PROFILE_CHANGED_NOTICE,
  regionProfileStore,
} from './regionProfile.svelte';
import { toastStore } from './toast.svelte';
import { WIDGET_TAG_PROFILE } from '$lib/test/fixtures/regionSlot';

describe('healthNotice', () => {
  const up = {
    ok: true,
    lastChecked: 1,
    error: null,
    health: { status: 'ok' as const, frame_engine: { reachable: true } },
  };

  it('says nothing before the first poll has settled, even though nothing is ok yet', () => {
    expect(
      healthNotice({ ok: false, lastChecked: null, error: null, health: null }, 'h'),
    ).toBeNull();
  });

  it('says nothing about a healthy API: pro apps show no permanent status pill', () => {
    expect(healthNotice(up, 'h')).toBeNull();
  });

  it('says nothing when only the optional VLM is unreachable (the global "degraded")', () => {
    const noVlm = { ...up, health: { ...up.health, status: 'degraded' as const } };
    expect(healthNotice(noVlm, 'h')).toBeNull();
  });

  it('is "down" with the served reason when the API cannot be reached', () => {
    const n = healthNotice(
      { ok: false, lastChecked: 1, error: 'Failed to fetch', health: null },
      'localhost:5184',
    );
    expect(n).toMatchObject({ level: 'down', label: 'API unreachable' });
    expect(n?.detail).toContain('localhost:5184');
    expect(n?.detail).toContain('Failed to fetch');
  });

  it('is "down" when the API answers that it is down', () => {
    const n = healthNotice(
      { ok: false, lastChecked: 1, error: null, health: { status: 'down' } },
      'h',
    );
    expect(n).toMatchObject({ level: 'down', label: 'API down' });
  });

  it('is "degraded" when the inference server cannot be reached', () => {
    const n = healthNotice(
      {
        ...up,
        health: {
          status: 'degraded',
          frame_engine: { reachable: false, detail: 'connection refused' },
        },
      },
      'h',
    );
    expect(n).toEqual({
      level: 'degraded',
      label: 'Inference server unreachable',
      detail: 'connection refused',
    });
  });
});

describe('healthStore.poll feeds the region-profile gate', () => {
  afterEach(() => {
    regionProfileStore.reset();
    toastStore.toasts = [];
    vi.unstubAllGlobals();
  });

  function serve(body: unknown): void {
    // healthStore.poll() now fires two requests (global health for the
    // chip, scoped health for the region profile) — a fresh Response
    // per call, since a Response's body can only be read once.
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(
        () =>
          new Response(JSON.stringify(body), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          }),
      ),
    );
  }

  it('a poll that drops the seeded profile raises the reload notice', async () => {
    regionProfileStore.seed(WIDGET_TAG_PROFILE);
    serve({ status: 'ok', region_profile: null });
    await healthStore.poll();
    expect(toastStore.toasts.map((t) => t.text)).toEqual([REGION_PROFILE_CHANGED_NOTICE]);
  });

  it('a poll serving the same profile is silent', async () => {
    regionProfileStore.seed(WIDGET_TAG_PROFILE);
    serve({ status: 'ok', region_profile: WIDGET_TAG_PROFILE });
    await healthStore.poll();
    expect(toastStore.toasts).toEqual([]);
  });
});
