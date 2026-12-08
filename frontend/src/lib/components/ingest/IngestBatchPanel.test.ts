/**
 * Piece 11 (Ingest UI plan §A.6):
 * the server-path batch panel, gated on served `batch.source_roots`
 * being non-empty (the page only mounts this component in that case —
 * see `src/routes/ingest/+page.svelte` — so this test doesn't re-cover
 * that gate, only the panel's own submit/render behavior).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IngestBatchPanel from './IngestBatchPanel.svelte';
import { ingestBatch } from '$lib/api_ingest';
import { toastStore } from '$stores/toast.svelte';
import { resolveIngestConfig } from '$lib/ingest/ingestConfig';
import { servedIngestConfig } from '$lib/test/fixtures/ingestConfig';
import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';

vi.mock('$lib/api_ingest', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_ingest')>('$lib/api_ingest');
  return { ...actual, ingestBatch: vi.fn() };
});

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

beforeEach(() => {
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target.remove();
  vi.restoreAllMocks();
});

function servedResponse(
  overrides: Partial<CurationBatchIngestResponse> = {},
): CurationBatchIngestResponse {
  return {
    status: 'partial',
    summary: {
      successful: 1,
      duplicates: 0,
      failed: 1,
      crops_indexed: 1,
      n_embedded: 0,
      n_not_embedded: 0,
      n_embed_failed: 0,
      n_filtered: 0,
      detector_failures: 0,
      indexed_global: 0,
      indexed_vehicles: 0,
      indexed_people: 0,
      indexed_faces: 0,
      indexed_ocr: 0,
      near_duplicates: 0,
    },
    results: [
      {
        status: 'success',
        image_id: 'img-1',
        image_path: '/data/a.jpg',
        imohash: 'h',
        n_crops: 1,
        n_regions: 0,
        n_embedded: 0,
        n_not_embedded: 0,
        n_embed_failed: 0,
        n_filtered: 0,
        detector_errors: [],
        error: null,
        error_kind: null,
        source_identifier: null,
        refreshed: false,
        human_geometry_kept: 0,
      },
      {
        status: 'failed',
        image_id: '',
        image_path: '/data/b.jpg',
        imohash: '',
        n_crops: 0,
        n_regions: 0,
        n_embedded: 0,
        n_not_embedded: 0,
        n_embed_failed: 0,
        n_filtered: 0,
        detector_errors: [],
        error: 'not a servable path',
        error_kind: 'unservable_path',
        source_identifier: null,
        refreshed: false,
        human_geometry_kept: 0,
      },
    ],
    ...overrides,
  };
}

function textarea(): HTMLTextAreaElement {
  return target.querySelector('textarea')!;
}

describe('IngestBatchPanel', () => {
  it('renders the served source roots read-only', () => {
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive', '/data/incoming'],
        },
      },
    });
    flushSync();
    expect(target.textContent).toContain('/data/archive');
    expect(target.textContent).toContain('/data/incoming');
  });

  it('submits POST /ingest/batch with the entered paths and shows the summary', async () => {
    vi.mocked(ingestBatch).mockResolvedValue(servedResponse());
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    const ta = textarea();
    ta.value = '/data/archive/a.jpg\n/data/archive/b.jpg';
    ta.dispatchEvent(new Event('input'));
    flushSync();
    const submitBtn = [...target.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Ingest 2 paths'),
    );
    expect(submitBtn).toBeTruthy();
    submitBtn!.click();
    await vi.waitFor(() => {
      expect(ingestBatch).toHaveBeenCalled();
    });
    const call = vi.mocked(ingestBatch).mock.calls[0]![0];
    expect(call.items.map((i) => i.path)).toEqual([
      '/data/archive/a.jpg',
      '/data/archive/b.jpg',
    ]);
    // Only a path and a source tag per item, and nothing else on the
    // request: labeled data comes in through the dataset import.
    expect(call).toEqual({
      items: [
        { path: '/data/archive/a.jpg', source: 'batch' },
        { path: '/data/archive/b.jpg', source: 'batch' },
      ],
    });
    flushSync();
    await vi.waitFor(() => {
      flushSync();
      expect(target.textContent).toContain('successful 1');
    });
    expect(target.textContent).toContain('failed 1');
  });

  it('groups and filters failures by the served error_kind', async () => {
    vi.mocked(ingestBatch).mockResolvedValue(servedResponse());
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    textarea().value = '/data/archive/b.jpg';
    textarea().dispatchEvent(new Event('input'));
    flushSync();
    const submitBtn = [...target.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Ingest 1 path'),
    );
    submitBtn!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(target.textContent).toContain('unservable_path');
    });
    expect(target.textContent).toContain('not a servable path');
  });

  it('offers no label-import controls (one paths box, one source tag)', () => {
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    expect(target.querySelectorAll('textarea')).toHaveLength(1);
    expect(target.querySelectorAll('input[type="checkbox"]')).toHaveLength(0);
    expect(target.textContent).not.toMatch(/label|mismatch/i);
  });

  it('blocks submit when the entered path count exceeds the served batch.max_items', () => {
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
          batchMaxItems: 1,
        },
      },
    });
    flushSync();
    textarea().value = '/data/archive/a.jpg\n/data/archive/b.jpg';
    textarea().dispatchEvent(new Event('input'));
    flushSync();
    expect(target.textContent).toContain('exceeds');
    const submitBtn = [...target.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Ingest 2 paths'),
    );
    expect(submitBtn?.disabled).toBe(true);
  });

  it('lists the served failures of later detectors, one line each', async () => {
    const base = servedResponse();
    vi.mocked(ingestBatch).mockResolvedValue({
      ...base,
      summary: { ...base.summary, detector_failures: 1 },
      results: [
        {
          ...base.results[0]!,
          detector_errors: [
            { detector: 1, model: 'coarse_model', error: 'classifier unavailable' },
            { detector: 2, model: 'finer_model', error: 'out of memory' },
          ],
        },
        base.results[1]!,
      ],
    });
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    textarea().value = '/data/archive/a.jpg';
    textarea().dispatchEvent(new Event('input'));
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Ingest 1 path'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        target.querySelector('[data-testid="batch-secondary-failures"]')?.textContent,
      ).toContain('detector failed 1');
    });
    expect(
      target.querySelector('[data-testid="batch-secondary-list"]')?.textContent,
    ).toContain('detector coarse_model failed: classifier unavailable');
    expect(
      target.querySelector('[data-testid="batch-secondary-list"]')?.textContent,
    ).toContain('detector finer_model failed: out of memory');
    expect(target.textContent).not.toContain('secondary detector');
  });

  it('shows the served embedding totals and lists the files left without a vector', async () => {
    const base = servedResponse();
    vi.mocked(ingestBatch).mockResolvedValue({
      ...base,
      summary: {
        ...base.summary,
        n_embedded: 7,
        n_not_embedded: 2,
        n_embed_failed: 1,
        n_filtered: 3,
      },
      results: [
        { ...base.results[0]!, n_embedded: 5, n_not_embedded: 2, n_embed_failed: 1 },
      ],
    });
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    const ta = textarea();
    ta.value = '/data/archive/a.jpg';
    ta.dispatchEvent(new Event('input'));
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Ingest 1 path'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        target.querySelector('[data-testid="batch-embedding-totals"]'),
      ).not.toBeNull();
    });
    const totals = target.querySelector(
      '[data-testid="batch-embedding-totals"]',
    )!.textContent!;
    expect(totals).toContain('embedded 7');
    expect(totals).toContain('not embedded 2');
    expect(totals).toContain('encoder failed 1');
    expect(totals).toContain('filtered out 3');
    expect(
      target.querySelector('[data-testid="batch-not-embedded-list"]')?.textContent,
    ).toContain('/data/a.jpg');
  });

  it('the submit button is disabled with no paths (never sends an empty items list)', () => {
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    const btn = [...target.querySelectorAll('button')].find((b) =>
      b.textContent?.includes('Ingest 0 paths'),
    );
    expect(btn?.disabled).toBe(true);
  });

  it('renders one failure row per served result when a path was listed twice', async () => {
    const failed = servedResponse().results[1]!;
    vi.mocked(ingestBatch).mockResolvedValue(
      servedResponse({
        results: [failed, { ...failed }],
        summary: { ...servedResponse().summary, successful: 0, failed: 2 },
      }),
    );
    instance = mount(IngestBatchPanel, {
      target,
      props: {
        config: {
          ...resolveIngestConfig(servedIngestConfig()),
          batchSourceRoots: ['/data/archive'],
        },
      },
    });
    flushSync();
    textarea().value = '/data/b.jpg\n/data/b.jpg';
    textarea().dispatchEvent(new Event('input'));
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Ingest 2 paths'))!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(target.querySelectorAll('[aria-label="Failed images"] li').length).toBe(2);
    });
  });

  describe('the act and its message', () => {
    function mountPanel(): void {
      instance = mount(IngestBatchPanel, {
        target,
        props: {
          config: {
            ...resolveIngestConfig(servedIngestConfig()),
            batchSourceRoots: ['/data/archive'],
          },
        },
      });
      flushSync();
    }

    async function submitOnePath(): Promise<void> {
      const ta = textarea();
      ta.value = '/data/archive/a.jpg';
      ta.dispatchEvent(new Event('input'));
      flushSync();
      [...target.querySelectorAll('button')]
        .find((b) => b.textContent?.includes('Ingest 1 path'))!
        .click();
      await vi.waitFor(() => expect(ingestBatch).toHaveBeenCalled());
      await vi.waitFor(() => expect(toastStore.toasts.length).toBeGreaterThan(0));
    }

    afterEach(() => {
      toastStore.toasts = [];
    });

    it('is a secondary button: the bulk ingest above it is the one primary of the tab', () => {
      mountPanel();
      const submit = [...target.querySelectorAll('button')].find((b) =>
        b.textContent?.includes('Ingest 0 paths'),
      )!;
      expect(submit.className).not.toContain('btn-primary');
    });

    it('answers a partial result with a warning, not a success message', async () => {
      vi.mocked(ingestBatch).mockResolvedValue(servedResponse({ status: 'partial' }));
      mountPanel();
      await submitOnePath();
      expect(toastStore.toasts.at(-1)!.kind).toBe('warn');
    });

    it('answers a full success with a success message', async () => {
      vi.mocked(ingestBatch).mockResolvedValue(servedResponse({ status: 'success' }));
      mountPanel();
      await submitOnePath();
      expect(toastStore.toasts.at(-1)!.kind).toBe('success');
    });

    it('answers an error result with an error message', async () => {
      vi.mocked(ingestBatch).mockResolvedValue(servedResponse({ status: 'error' }));
      mountPanel();
      await submitOnePath();
      expect(toastStore.toasts.at(-1)!.kind).toBe('error');
    });
  });
});
