import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { TrainingCohortSummary } from '$lib/api_train';
import { createTrainCohortsController } from '$lib/train/trainCohortsController.svelte';
import TrainingCohortsPanel from './TrainingCohortsPanel.svelte';

const SUMMARY: TrainingCohortSummary = {
  cohorts: [
    {
      id: 'validated',
      label: 'Validated',
      description: 'Human-validated',
      cutoffs: {},
      endpoint: '/crops',
      params: { label_validated: true },
      row_kind: 'crop',
      total: 12,
      total_capped: false,
      total_unknown: false,
    },
    {
      id: 'detector_proposals',
      label: 'Detector proposals not decided',
      description: 'Nobody has decided it',
      cutoffs: {},
      endpoint: '/crops',
      params: { review_tab: 'to_label' },
      row_kind: 'crop',
      total: 4,
      total_capped: false,
      total_unknown: false,
    },
  ],
  rows: [
    {
      class_id: 1,
      class_name: 'cog',
      display_name: 'Cog',
      kind: 'class',
      counts: { validated: 9, detector_proposals: 1 },
      counts_unknown: [],
    },
    {
      class_id: 2,
      class_name: 'bolt',
      display_name: 'Bolt',
      kind: 'class',
      counts: { validated: 0, detector_proposals: 0 },
      counts_unknown: [],
    },
    {
      class_id: null,
      class_name: 'tram',
      display_name: 'Tram',
      kind: 'detector',
      counts: { validated: 0, detector_proposals: 3 },
      counts_unknown: [],
    },
  ],
};

let urls: string[] = [];
let served: TrainingCohortSummary = SUMMARY;
function serve(): void {
  urls = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      urls.push(String(url));
      const body = String(url).includes('/training_cohorts/summary')
        ? served
        : { items: [], total: 0, next_cursor: null, limit: 24 };
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      });
    }),
  );
}
afterEach(() => vi.unstubAllGlobals());

async function render(summary: TrainingCohortSummary = SUMMARY): Promise<HTMLElement> {
  served = summary;
  serve();
  const el = mountUi(TrainingCohortsPanel, { ctl: createTrainCohortsController() });
  await vi.waitFor(() => {
    flushSync();
    expect(el.querySelector('table')).not.toBeNull();
  });
  return el;
}
const classes = (el: HTMLElement) =>
  [...el.querySelectorAll('tbody tr td:first-child')].map((c) =>
    c.textContent?.replace('detector label', '').trim(),
  );

describe('TrainingCohortsPanel', () => {
  it('shows an unfinished count as "many" and a capped total as "10,000+", never 0', async () => {
    const el = await render({
      cohorts: [
        { ...SUMMARY.cohorts[0]!, total: 10000, total_capped: true },
        { ...SUMMARY.cohorts[1]!, total: 0, total_unknown: true },
      ],
      rows: [
        {
          ...SUMMARY.rows[1]!,
          counts_unknown: ['detector_proposals'],
        },
      ],
    });
    const heads = [...el.querySelectorAll('thead th')].map((h) => h.textContent);
    expect(heads.join('|')).toContain('Validated (10,000+)');
    expect(heads.join('|')).toContain('(many)');
    const cells = [...el.querySelectorAll('tbody tr td')].map((c) =>
      c.textContent?.trim(),
    );
    expect(cells).toContain('many');
    expect(cells.slice(1)).not.toContain('0,0');
    expect(el.querySelector('[data-testid="cohorts-hidden"]')).toBeNull();
  });

  it('reads the matrix in one request, never one per class, and hides empty rows', async () => {
    const el = await render();
    expect(urls.filter((u) => u.includes('training_cohorts'))).toHaveLength(1);
    expect(classes(el)).toEqual(['Tram', 'Cog']);
    expect(el.querySelector('[data-testid="cohorts-hidden"]')!.textContent).toContain(
      '1 class with',
    );
  });

  it('turning "Hide empty" off shows every row', async () => {
    const el = await render();
    const box = el.querySelector<HTMLInputElement>('[data-testid="cohorts-hide-empty"]')!;
    box.click();
    flushSync();
    expect(classes(el)).toEqual(['Tram', 'Cog', 'Bolt']);
  });

  it('the filter keeps the classes that match', async () => {
    const el = await render();
    const input = el.querySelector<HTMLInputElement>('[data-testid="cohorts-filter"]')!;
    input.value = 'tra';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(classes(el)).toEqual(['Tram']);
  });

  it('a count opens the preview in a Drawer; a zero has no link', async () => {
    const el = await render();
    const buttons = [...el.querySelectorAll('tbody button')];
    expect(buttons.map((b) => b.getAttribute('aria-label'))).toEqual([
      'Preview 3 Detector proposals not decided for Tram',
      'Preview 1 Detector proposals not decided for Cog',
      'Preview 9 Validated for Cog',
    ]);
    (buttons.at(-1) as HTMLButtonElement).click();
    await vi.waitFor(() => {
      flushSync();
      expect(document.querySelector('[data-testid="drawer"]')).not.toBeNull();
    });
    expect(document.querySelector('[data-testid="cohort-preview"]')).not.toBeNull();
    expect(urls.some((u) => u.includes('/crops'))).toBe(true);
  });

  it('a detector-only cell previews by the detector class name and the to_label queue, not a class', async () => {
    const el = await render();
    const btn = [...el.querySelectorAll('tbody button')].find((b) =>
      b.getAttribute('aria-label')?.includes('for Tram'),
    ) as HTMLButtonElement;
    expect(btn).toBeDefined();
    btn.click();
    await vi.waitFor(() =>
      expect(urls.some((u) => u.includes('review_tab=to_label'))).toBe(true),
    );
    const u = urls.find((x) => x.includes('review_tab=to_label'))!;
    expect(u).toContain('detector_class_name=tram');
    expect(new URL(u, 'http://x').searchParams.has('class_name')).toBe(false);
  });

  it('opens sorted by what is still detector-only, largest first, and that column comes right after Class', async () => {
    const el = await render();
    const heads = [...el.querySelectorAll('thead th')].map((h) => h.textContent?.trim());
    expect(heads[1]).toContain('Detector proposals not decided');
    expect(classes(el)).toEqual(['Tram', 'Cog']);
  });
});
