import { describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import CameraTable from './CameraTable.svelte';

const sentinels = stubSentinels();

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
  it('shows the busiest 25 cameras first and shows 25 more when the end of the table is near', () => {
    const cameras = Array.from({ length: 60 }, (_, i) => camera(i + 1));
    const el = mountUi(CameraTable, { cameras, timeSourceLabels: {}, offsetLabels: {} });
    expect(el.textContent).toContain('Model 60');
    expect(el.textContent).not.toContain('Model 10 ');
    expect(el.querySelectorAll('tbody tr').length).toBe(25);
    sentinels.enter();
    flushSync();
    expect(el.querySelectorAll('tbody tr').length).toBe(50);
  });
});
