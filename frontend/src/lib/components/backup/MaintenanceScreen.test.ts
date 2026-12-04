import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { MaintenanceState } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import { maintenance } from '$stores/maintenance.svelte';
import MaintenanceScreen from './MaintenanceScreen.svelte';

const STATE: MaintenanceState = {
  level: 'offline',
  reason: 'restore',
  run_id: 'r1',
  step: 6,
  steps_total: 11,
  label: 'Putting your library back',
  message: 'Please wait. This page comes back by itself when the copy is in place.',
  since: '2026-11-30T03:12:00Z',
};

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date('2026-11-30T03:17:03Z'));
});
afterEach(() => {
  maintenance.reset();
  vi.useRealTimers();
});

const show = (over: Partial<MaintenanceState>) => {
  maintenance.accept({ ...STATE, ...over });
  const el = mountUi(MaintenanceScreen);
  flushSync();
  return el;
};

describe('the maintenance screen', () => {
  it('shows nothing while the server is open', () => {
    const el = mountUi(MaintenanceScreen);
    expect(el.textContent?.trim()).toBe('');
    expect(document.querySelector('[role="dialog"]')).toBeNull();
  });

  it('covers the app with the served label, message, step and time while offline', () => {
    show({});
    const dialog = document.querySelector('[role="dialog"]')!;
    expect(dialog.getAttribute('aria-label')).toBe(STATE.label);
    expect(dialog.textContent).toContain(STATE.label);
    expect(dialog.textContent).toContain(STATE.message);
    expect(dialog.textContent).toContain('Step 6 of 11');
    expect(dialog.textContent).toContain('5m 03s');
    expect(dialog.querySelector('button, a, input')).toBeNull();
  });

  it('counts the time on and follows the served step', () => {
    show({});
    vi.advanceTimersByTime(7000);
    flushSync();
    expect(document.body.textContent).toContain('5m 10s');
    maintenance.accept({ ...STATE, step: 7 });
    flushSync();
    expect(document.body.textContent).toContain('Step 7 of 11');
  });

  it('is a slim banner, not a cover, while only reads are served', () => {
    show({ level: 'read_only', step: 2 });
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    const banner = document.querySelector('[data-testid="maintenance-banner"]')!;
    expect(banner.getAttribute('role')).toBe('status');
    expect(banner.textContent).toContain(STATE.label);
    expect(banner.textContent).toContain(STATE.message);
  });

  it('draws the banner on an opaque surface so the page never prints through it', () => {
    show({ level: 'read_only', step: 2 });
    const banner = document.querySelector('[data-testid="maintenance-banner"]')!;
    expect(banner.className).toContain('bg-surface-1');
    expect(banner.className).not.toMatch(/bg-warn-soft/);
  });

  it('stacks the banner rows below the md breakpoint', () => {
    show({ level: 'read_only', step: 2 });
    const row = document.querySelector('[data-testid="maintenance-banner"] > div')!;
    expect(row.className).toContain('flex-col');
    expect(row.className).toContain('md:flex-row');
  });

  it('gives the app the height of the banner while it shows and takes it back after', () => {
    const root = document.documentElement.style;
    show({ level: 'read_only', step: 2 });
    expect(root.getPropertyValue('--maintenance-bar-height')).not.toBe('');
    maintenance.accept({ ...STATE, level: 'off' });
    flushSync();
    expect(root.getPropertyValue('--maintenance-bar-height')).toBe('');
  });

  it('leaves out the step and the time the server did not serve', () => {
    show({ step: 0, steps_total: 0, since: null });
    expect(document.body.textContent).not.toContain('Step');
    expect(document.body.textContent).not.toContain('Working for');
  });

  it('goes away when the server is open again', () => {
    show({});
    maintenance.accept({ ...STATE, level: 'off' });
    flushSync();
    expect(document.querySelector('[role="dialog"]')).toBeNull();
  });
});
