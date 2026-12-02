import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { PointsInstall, PointsStatus } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';

const api = vi.hoisted(() => ({ get: vi.fn(), install: vi.fn() }));
vi.mock('$lib/api_libraryPoints', () => ({
  getPoints: api.get,
  installPoints: api.install,
}));
import { PointsController } from './pointsInstall.svelte';

const install = (over: Partial<PointsInstall> = {}): PointsInstall => ({
  job_id: 'j1',
  state: 'running',
  state_label: 'Running',
  phase: 'load',
  phase_label: 'Loading the places',
  done: 10,
  total: 100,
  error: null,
  ...over,
});
const served = (over: Partial<PointsStatus> = {}): PointsStatus => ({
  sentence: 'Served sentence.',
  offer: {
    release: 'r1',
    download_label: 'up to 375 MB',
    loaded_label: 'about 730 MB',
    sentence: 'Served offer.',
  },
  loaded: null,
  install: null,
  licence_sentence: 'Served licence.',
  attribution_sentence: 'Served credit.',
  ...over,
});

beforeEach(() => {
  api.get.mockReset();
  api.install.mockReset();
});

describe('PointsController', () => {
  it('reads the status and offers the install when nothing runs', async () => {
    api.get.mockResolvedValue(served());
    const c = new PointsController();
    await c.load();
    expect(c.status).toBe('ready');
    expect(c.canInstall).toBe(true);
    expect(c.running).toBe(false);
  });

  it.each(['queued', 'running', 'paused', 'cancelling'])(
    'an install in state %s is running: no second install, and it is polled',
    async (state) => {
      api.get.mockResolvedValue(served({ install: install({ state }) }));
      const c = new PointsController();
      await c.load();
      expect(c.running).toBe(true);
      expect(c.canInstall).toBe(false);
    },
  );

  it.each(['completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'])(
    'an install that ended (%s) can be started again',
    async (state) => {
      api.get.mockResolvedValue(served({ install: install({ state }) }));
      const c = new PointsController();
      await c.load();
      expect(c.running).toBe(false);
      expect(c.canInstall).toBe(true);
    },
  );

  it('a failed first read says so and keeps nothing', async () => {
    api.get.mockRejectedValue(new ApiError(503, '/points', null));
    const c = new PointsController();
    await c.load();
    expect(c.status).toBe('failed');
    expect(c.points).toBeNull();
  });

  it('starts the whole-world install once and shows the status it answers', async () => {
    api.get.mockResolvedValue(served());
    api.install.mockResolvedValue(
      served({ install: install({ state: 'queued', total: null }) }),
    );
    const c = new PointsController();
    await c.load();
    await c.start();
    expect(api.install).toHaveBeenCalledWith({ countries: null });
    expect(c.running).toBe(true);
    expect(c.notice).toBeNull();
  });

  it('says the served sentence of a refused start and keeps the status on screen', async () => {
    api.get.mockResolvedValue(served());
    api.install.mockRejectedValue(
      new ApiError(409, '/points/install', {
        detail: { error: 'job_busy', message: 'Served: an install is already running.' },
      }),
    );
    const c = new PointsController();
    await c.load();
    await c.start();
    expect(c.notice).toBe('Served: an install is already running.');
    expect(c.points?.sentence).toBe('Served sentence.');
    expect(c.starting).toBe(false);
  });

  it('a poll read that fails keeps the last status', async () => {
    api.get.mockResolvedValueOnce(served({ install: install() }));
    const c = new PointsController();
    await c.load();
    api.get.mockRejectedValueOnce(new Error('network'));
    await c.refresh();
    expect(c.points?.install?.done).toBe(10);
  });
});
