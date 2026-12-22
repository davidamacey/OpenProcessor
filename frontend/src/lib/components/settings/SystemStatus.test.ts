import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { getSystemStatus } from '$lib/api_stats';
import type { SystemStatus as ServedStatus } from '$lib/types_health';
import { healthStore } from '$stores/health.svelte';
import SystemPage from '../../../routes/p/[project]/settings/system/+page.svelte';
import SystemStatus from './SystemStatus.svelte';

vi.mock('$lib/api_capabilities', () => ({
  getCapabilities: vi.fn().mockResolvedValue({
    footprint: 'standard',
    tiers: null,
    gpu: null,
    features: [],
  }),
}));
vi.mock('$lib/api_stats', async (importActual) => ({
  ...(await importActual<typeof import('$lib/api_stats')>()),
  getSystemStatus: vi.fn(),
}));

const SERVED: ServedStatus = {
  status: 'ready',
  version: '0.7.0',
  services: [
    {
      key: 'api',
      label: 'API',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'Version 0.7.0',
    },
    {
      key: 'database',
      label: 'Database',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'ok',
    },
    {
      key: 'queue',
      label: 'Task queue',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'ok',
    },
    {
      key: 'inference',
      label: 'Inference server',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'is_server_live OK',
    },
    {
      key: 'library',
      label: 'Library store',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'ok',
    },
    {
      key: 'models',
      label: 'Models',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: '6 required models READY',
    },
    {
      key: 'faces',
      label: 'Faces',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'Face recognition is on.',
    },
    {
      key: 'disk',
      label: 'Disk space',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: '62.0% of the data volume is free',
    },
    {
      key: 'vlm',
      label: 'Labeling model (VLM)',
      ok: true,
      level: 'ok',
      level_label: 'OK',
      detail: 'qwen-vl',
    },
  ],
};

function serve(patch: Partial<typeof healthStore> = {}): void {
  Object.assign(healthStore, {
    ok: true,
    lastChecked: Date.now(),
    error: null,
    health: {
      status: 'ok',
      version: '0.7.0',
      frame_engine: { reachable: true },
      vlm: { reachable: true, model: 'qwen-vl' },
    },
    ...patch,
  });
}

beforeEach(() => {
  vi.mocked(getSystemStatus).mockResolvedValue(SERVED);
});

afterEach(() => {
  Object.assign(healthStore, { ok: false, lastChecked: null, error: null, health: null });
  vi.restoreAllMocks();
  vi.mocked(getSystemStatus).mockReset();
});

const rowOf = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-service="${id}"]`);

describe('System status', () => {
  it('lists the API, every service readiness judges and the VLM, each with its state', async () => {
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'disk')).not.toBeNull());
    for (const row of SERVED.services) {
      const shown = rowOf(el, row.key)!;
      expect(shown.textContent).toContain(row.label);
      expect(shown.textContent).toContain(row.detail);
    }
  });

  it('gives every healthy service the one word the API serves', async () => {
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'vlm')).not.toBeNull());
    const words = [...el.querySelectorAll('[data-service] .chip')].map((c) =>
      c.textContent?.trim(),
    );
    expect(words).toHaveLength(SERVED.services.length);
    expect(new Set(words)).toEqual(new Set(['OK']));
    expect(el.textContent).not.toContain('Online');
  });

  it('marks a service that is down, with what the API said about it', async () => {
    vi.mocked(getSystemStatus).mockResolvedValue({
      ...SERVED,
      status: 'not_ready',
      services: SERVED.services.map((s) =>
        s.key === 'database'
          ? {
              ...s,
              ok: false,
              level: 'error' as const,
              level_label: 'Problem',
              detail: 'timeout after 2.0s',
            }
          : s,
      ),
    });
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'database')).not.toBeNull());
    const database = rowOf(el, 'database')!;
    expect(database.textContent).toContain('Problem');
    expect(database.textContent).toContain('timeout after 2.0s');
    expect(rowOf(el, 'queue')!.textContent).toContain('OK');
  });

  it.each([
    ['ok', 'ok', 'OK', 'OK'],
    ['warning', 'low', 'Low', '6.4% of the data volume is free'],
    ['error', 'critical', 'Critical', '2.0% of the data volume is free'],
  ] as const)('shows the disk row at level %s as %s', async (level, _s, word, detail) => {
    vi.mocked(getSystemStatus).mockResolvedValue({
      ...SERVED,
      services: SERVED.services.map((s) =>
        s.key === 'disk'
          ? { ...s, ok: level !== 'error', level, level_label: word, detail }
          : s,
      ),
    });
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'disk')).not.toBeNull());
    const chip = rowOf(el, 'disk')!.querySelector('.chip')!;
    expect(chip.textContent).toContain(word);
    expect(chip.className).toContain(
      { ok: 'success', warning: 'warn', error: 'danger' }[level],
    );
  });

  it('shows a VLM that is not set up as neutral, with what it is for', async () => {
    vi.mocked(getSystemStatus).mockResolvedValue({
      ...SERVED,
      services: SERVED.services.map((r) =>
        r.key === 'vlm'
          ? {
              ...r,
              level: 'off' as const,
              level_label: 'Not set up',
              detail:
                'Needed only for labeling in projects; turn on the vlm tier to use it.',
            }
          : r,
      ),
    });
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'vlm')).not.toBeNull());
    const vlm = rowOf(el, 'vlm')!;
    expect(vlm.textContent).toContain('Not set up');
    expect(vlm.textContent).not.toContain('Not reachable');
    expect(vlm.textContent).toContain('Needed only for labeling in projects');
    expect(vlm.querySelector('.chip')!.className).not.toContain('danger');
  });

  it('shows a configured VLM that does not answer as a problem', async () => {
    vi.mocked(getSystemStatus).mockResolvedValue({
      ...SERVED,
      services: SERVED.services.map((r) =>
        r.key === 'vlm'
          ? {
              ...r,
              ok: false,
              level: 'error' as const,
              level_label: 'Not reachable',
              detail: 'qwen-vl: timeout',
            }
          : r,
      ),
    });
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'vlm')).not.toBeNull());
    expect(rowOf(el, 'vlm')!.textContent).toContain('Not reachable');
    expect(rowOf(el, 'vlm')!.querySelector('.chip')!.className).toContain('danger');
  });

  it('says the service list did not load, shows no invented rows, and reads again on request', async () => {
    vi.mocked(getSystemStatus).mockRejectedValueOnce(new Error('Server error'));
    serve();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="system-services-failed"]')).not.toBeNull(),
    );
    expect(el.querySelector('[data-service]')).toBeNull();
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await vi.waitFor(() => expect(rowOf(el, 'database')).not.toBeNull());
  });

  it('says the API cannot be reached, with the reason, and names no other service', () => {
    serve({ ok: false, error: 'Failed to fetch' });
    const el = mountUi(SystemStatus);
    const down = el.querySelector('[data-testid="system-status-unreachable"]')!;
    expect(down.textContent).toContain('Failed to fetch');
    expect(down.textContent).toContain('Unreachable');
    expect(rowOf(el, 'database')).toBeNull();
    expect(getSystemStatus).not.toHaveBeenCalled();
  });

  it('shows a skeleton, not a verdict, before the first poll settles', () => {
    Object.assign(healthStore, { lastChecked: null, health: null });
    const el = mountUi(SystemStatus);
    expect(el.querySelector('[data-service]')).toBeNull();
    expect(el.querySelector('[data-testid="system-status-unreachable"]')).toBeNull();
  });

  it('checks again on request: the health poll and the service list are read again', async () => {
    serve();
    const poll = vi.spyOn(healthStore, 'poll').mockResolvedValue();
    const el = mountUi(SystemStatus);
    await vi.waitFor(() => expect(rowOf(el, 'disk')).not.toBeNull());
    expect(getSystemStatus).toHaveBeenCalledTimes(1);
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Refresh'))!
      .click();
    flushSync();
    expect(poll).toHaveBeenCalledTimes(1);
    await vi.waitFor(() => expect(getSystemStatus).toHaveBeenCalledTimes(2));
  });

  it('is the page of the System status section of Settings', async () => {
    serve();
    const el = mountUi(SystemPage);
    expect(el.querySelector('h1')?.textContent).toBe('System status');
    await vi.waitFor(() => expect(rowOf(el, 'database')).not.toBeNull());
  });
});
