import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { healthStore } from '$stores/health.svelte';
import SystemPage from '../../../routes/p/[project]/settings/system/+page.svelte';
import SystemStatus from './SystemStatus.svelte';

function serve(patch: Partial<typeof healthStore>): void {
  Object.assign(healthStore, {
    ok: true,
    lastChecked: Date.now(),
    error: null,
    health: {
      status: 'ok',
      version: '0.7.0',
      triton: { reachable: true },
      vlm: { reachable: true, model: 'qwen-vl' },
    },
    ...patch,
  });
}

afterEach(() => {
  Object.assign(healthStore, { ok: false, lastChecked: null, error: null, health: null });
  vi.restoreAllMocks();
});

const rowOf = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-service="${id}"]`);

describe('System status', () => {
  it('lists the API, the inference server and the VLM, each with its state', () => {
    serve({});
    const el = mountUi(SystemStatus);
    expect(rowOf(el, 'api')?.textContent).toContain('Version 0.7.0');
    expect(rowOf(el, 'api')?.textContent).toContain('Online');
    expect(rowOf(el, 'inference')?.textContent).toContain('Online');
    expect(rowOf(el, 'vlm')?.textContent).toContain('qwen-vl');
  });

  it('marks a service that does not answer, with what the API said about it', () => {
    serve({
      health: {
        status: 'degraded',
        triton: { reachable: false, detail: 'connection refused' },
        vlm: { reachable: false, detail: 'no VLM endpoint is configured' },
      },
    });
    const el = mountUi(SystemStatus);
    const inference = rowOf(el, 'inference')!;
    expect(inference.textContent).toContain('Not reachable');
    expect(inference.textContent).toContain('connection refused');
    expect(rowOf(el, 'vlm')!.textContent).toContain('no VLM endpoint is configured');
    expect(rowOf(el, 'api')!.textContent).toContain('Online');
  });

  it('says the API cannot be reached, with the reason, and names no other service', () => {
    serve({ ok: false, error: 'Failed to fetch' });
    const el = mountUi(SystemStatus);
    const down = el.querySelector('[data-testid="system-status-unreachable"]')!;
    expect(down.textContent).toContain('Failed to fetch');
    expect(down.textContent).toContain('Unreachable');
    expect(rowOf(el, 'inference')).toBeNull();
  });

  it('shows a skeleton, not a verdict, before the first poll settles', () => {
    Object.assign(healthStore, { lastChecked: null, health: null });
    const el = mountUi(SystemStatus);
    expect(el.querySelector('[data-service]')).toBeNull();
    expect(el.querySelector('[data-testid="system-status-unreachable"]')).toBeNull();
  });

  it('checks again on request', async () => {
    serve({});
    const poll = vi.spyOn(healthStore, 'poll').mockResolvedValue();
    const el = mountUi(SystemStatus);
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Check again'))!
      .click();
    flushSync();
    expect(poll).toHaveBeenCalledTimes(1);
  });

  it('is the page of the System status section of Settings', () => {
    serve({});
    const el = mountUi(SystemPage);
    expect(el.querySelector('h1')?.textContent).toBe('System status');
    expect(rowOf(el, 'api')).not.toBeNull();
  });
});
