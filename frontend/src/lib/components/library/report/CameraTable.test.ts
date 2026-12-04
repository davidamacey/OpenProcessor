import { describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import CameraTable from './CameraTable.svelte';

const camera = (i: number) => ({
  make: 'Make',
  model: `Model ${i}`,
  serial_suffix: null,
  photos: i,
  videos: 0,
  time_sources: {},
  offsets: {},
  first_taken: null,
  last_taken: null,
});

describe('CameraTable', () => {
  it('shows the busiest 25 cameras first and loads 25 more on request', () => {
    const cameras = Array.from({ length: 60 }, (_, i) => camera(i + 1));
    const el = mountUi(CameraTable, { cameras, timeSourceLabels: {}, offsetLabels: {} });
    expect(el.textContent).toContain('Model 60');
    expect(el.textContent).not.toContain('Model 10 ');
    expect(el.querySelectorAll('tbody tr').length).toBe(25);
    el.querySelector<HTMLButtonElement>('[data-testid="cameras-more"]')!.click();
    flushSync();
    expect(el.querySelectorAll('tbody tr').length).toBe(50);
  });
});
