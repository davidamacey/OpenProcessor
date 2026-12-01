import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { CullingProfile } from '$contracts/ts/libraryWire';

const api = vi.hoisted(() => ({
  SUGGESTIONS_PAGE_LIMIT: 100,
  getCullingProfile: vi.fn(),
  putCullingProfile: vi.fn(),
  getCullingSuggestions: vi.fn(),
  applyCulling: vi.fn(),
}));
vi.mock('$lib/api_libraryStacks', () => api);
vi.mock('$lib/library/libraryActs', () => ({
  runAct: vi.fn(async (act, parts: unknown[], onchanged: () => void) => {
    await act.write(parts[0]);
    onchanged();
    return true;
  }),
}));

import { CullingStore } from './cullingStore.svelte';

const profile: CullingProfile = {
  thresholds: { blur_max: 0.3 },
  weights: { face_sharpness: 0.4 },
  revision: 2,
  json_schema: {},
};
const page = {
  next_cursor: null,
  total: 2,
  total_capped: false,
  total_unknown: false,
  photos: [],
  counts: { pick: 1, reject: 1, none: 0, pick_capped: false, reject_capped: false },
};

beforeEach(() => {
  vi.resetAllMocks();
  api.getCullingSuggestions.mockResolvedValue(page);
  api.getCullingProfile.mockResolvedValue(profile);
});

describe('CullingStore', () => {
  it('reads the suggestions with the served counts and the profile together', async () => {
    const store = new CullingStore();
    await store.load();
    expect(store.status).toBe('ready');
    expect(store.counts).toEqual({
      pick: 1,
      reject: 1,
      none: 0,
      pick_capped: false,
      reject_capped: false,
    });
    expect(store.profile?.revision).toBe(2);
  });

  it('counts with a dry run first and writes nothing until Apply', async () => {
    api.applyCulling.mockResolvedValue({
      dry_run: true,
      n_photos: 7,
      changes: {},
      op_id: null,
      job_id: null,
    });
    const store = new CullingStore();
    await store.load();
    store.accept = 'reject';
    await store.askPreview();
    expect(store.preview).toBe(7);
    expect(api.applyCulling).toHaveBeenCalledTimes(1);
    expect(api.applyCulling.mock.calls[0]![0]).toMatchObject({
      accept: 'reject',
      dry_run: true,
    });
    await store.apply();
    expect(api.applyCulling.mock.calls[1]![0]).toMatchObject({
      accept: 'reject',
      dry_run: false,
    });
    expect(store.preview).toBeNull();
  });

  it('saves the profile against the revision on screen', async () => {
    api.putCullingProfile.mockResolvedValue({ ...profile, revision: 3 });
    const store = new CullingStore();
    await store.load();
    const ok = await store.saveProfile({
      thresholds: { blur_max: 0.5 },
      weights: profile.weights,
    });
    expect(ok).toBe(true);
    expect(api.putCullingProfile).toHaveBeenCalledWith({
      thresholds: { blur_max: 0.5 },
      weights: { face_sharpness: 0.4 },
      expected_revision: 2,
    });
  });

  it('keeps the refusal of a save for the screen to show', async () => {
    const refusal = new Error('stale');
    api.putCullingProfile.mockRejectedValue(refusal);
    const store = new CullingStore();
    await store.load();
    expect(await store.saveProfile(profile)).toBe(false);
    expect(store.profileError).toBe(refusal);
  });
});
