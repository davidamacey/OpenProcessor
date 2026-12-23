import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IngestRunPanel from './IngestRunPanel.svelte';
import { ingestPathLookup, ingestUpload } from '$lib/api_ingest';
import { resolveIngestConfig } from '$lib/ingest/ingestConfig';
import { servedIngestConfig } from '$lib/test/fixtures/ingestConfig';
import { directUpload } from '$lib/ingest/directUpload';
import type { IngestFile } from '$lib/ingest/fileSource';
import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';
import { getProcessing } from '$lib/api_processing';
import { ApiError } from '$lib/api_errors';
import { projectsStore } from '$stores/projects.svelte';
import { toastStore } from '$stores/toast.svelte';
import { testProject } from '$lib/test/fixtures/projects';
import { processingView } from '$lib/test/fixtures/processing';

vi.mock('$lib/api_ingest', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_ingest')>('$lib/api_ingest');
  return { ...actual, ingestPathLookup: vi.fn(), ingestUpload: vi.fn() };
});

vi.mock('$lib/ingest/directUpload', () => ({ directUpload: vi.fn() }));
vi.mock('$lib/api_processing', () => ({ getProcessing: vi.fn() }));

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

function mkFile(id: string): IngestFile {
  return { id, relPath: id, file: new File(['x'], id), size: 1 };
}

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

describe('IngestRunPanel skip stages', () => {
  const okResponse = (id: string): CurationBatchIngestResponse =>
    ({
      status: 'success',
      summary: {},
      results: [{ status: 'success', image_path: id, source_identifier: id }],
    }) as unknown as CurationBatchIngestResponse;

  async function mountWithSkip(config = resolveIngestConfig(servedIngestConfig())) {
    vi.mocked(getProcessing).mockResolvedValue(processingView());
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockResolvedValue(okResponse('upload/a.jpg'));
    instance = mount(IngestRunPanel, {
      target,
      props: { files: [mkFile('a.jpg')], config },
    });
    await vi.waitFor(() => {
      flushSync();
      expect(target.querySelector('[data-testid="skip-stages"]')).not.toBeNull();
    });
  }

  it('sends the ticked stages with the upload', async () => {
    await mountWithSkip();
    target.querySelector<HTMLInputElement>('[data-testid="skip-stage-faces"]')!.click();
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Start')!
      .click();
    await vi.waitFor(() => expect(ingestUpload).toHaveBeenCalled());
    expect(vi.mocked(ingestUpload).mock.calls[0]![0].stages).toEqual({ faces: false });
  });

  it('sends no stages field when nothing is ticked', async () => {
    await mountWithSkip();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Start')!
      .click();
    await vi.waitFor(() => expect(ingestUpload).toHaveBeenCalled());
    expect(vi.mocked(ingestUpload).mock.calls[0]![0]).not.toHaveProperty('stages');
  });
});

describe('IngestRunPanel', () => {
  it('shows the served per-file error in the Failed tab', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockResolvedValue({
      status: 'partial',
      summary: {
        successful: 0,
        duplicates: 0,
        failed: 1,
        crops_indexed: 0,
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
          status: 'failed',
          image_id: '',
          image_path: 'upload/a.jpg',
          imohash: '',
          n_crops: 0,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: 'decode failed',
          error_kind: 'decode_failed',
          source_identifier: 'upload/a.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
      ],
    });
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg')],
        config: resolveIngestConfig(servedIngestConfig()),
      },
    });
    flushSync();
    const startBtn = [...target.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Start',
    );
    startBtn?.click();
    await vi.waitFor(() => {
      flushSync();
      expect(target.textContent).toContain('decode failed');
    });
  });

  it('says the next step beside a Start that cannot be pressed yet, at the standard size', () => {
    instance = mount(IngestRunPanel, {
      target,
      props: { files: [], config: resolveIngestConfig(servedIngestConfig()) },
    });
    flushSync();
    expect(
      target.querySelector('[data-testid="ingest-start-hint"]')!.textContent,
    ).toContain('choose the photos');
    const start = [...target.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Start',
    )!;
    expect(start.classList.contains('btn-primary')).toBe(true);
    expect(start.classList.contains('btn-sm')).toBe(false);
  });

  it('renders CSV content including the header and a failed row', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockResolvedValue({
      status: 'partial',
      summary: {
        successful: 0,
        duplicates: 0,
        failed: 1,
        crops_indexed: 0,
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
          status: 'failed',
          image_id: '',
          image_path: 'upload/a.jpg',
          imohash: '',
          n_crops: 0,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: 'decode failed',
          error_kind: 'decode_failed',
          source_identifier: 'upload/a.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
      ],
    });
    let capturedBlob: Blob | null = null;
    const originalCreateObjectURL = URL.createObjectURL;
    URL.createObjectURL = vi.fn((b: Blob) => {
      capturedBlob = b;
      return 'blob:test';
    });
    URL.revokeObjectURL = vi.fn();
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg')],
        config: resolveIngestConfig(servedIngestConfig()),
      },
    });
    flushSync();
    const startBtn = [...target.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Start',
    );
    startBtn?.click();
    await vi.waitFor(() => {
      flushSync();
      expect(target.textContent).toContain('Download CSV');
    });
    const dlBtn = [...target.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === 'Download CSV',
    );
    dlBtn?.click();
    expect(capturedBlob).toBeTruthy();
    const text = await (capturedBlob as unknown as Blob).text();
    expect(text).toContain('identifier,status,error,error_kind,image_id,n_crops');
    expect(text).toContain('decode failed');
    URL.createObjectURL = originalCreateObjectURL;
  });

  it('F-59: a duplicate-only re-upload says so instead of showing nothing', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({
      known_paths: { 'upload/a.jpg': 'img-1' },
    });
    vi.mocked(ingestUpload).mockReset();
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg')],
        config: resolveIngestConfig(servedIngestConfig()),
      },
    });
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Start')
      ?.click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        target.querySelector('[data-testid="ingest-all-skipped"]')?.textContent,
      ).toContain('1 already indexed');
    });
    expect(ingestUpload).not.toHaveBeenCalled();
    // The per-file list is on the Skipped tab, with the row visible.
    expect(target.textContent).toContain('Skipped (1)');
    expect(target.textContent).toContain('upload/a.jpg');
  });

  it('shows the served failures of later detectors on ingested files', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockResolvedValue({
      status: 'success',
      summary: {
        successful: 1,
        duplicates: 0,
        failed: 0,
        crops_indexed: 2,
        n_embedded: 0,
        n_not_embedded: 0,
        n_embed_failed: 0,
        n_filtered: 0,
        detector_failures: 1,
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
          image_path: '/uploads/ab.jpg',
          imohash: 'h',
          n_crops: 2,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          error: null,
          error_kind: null,
          source_identifier: 'upload/a.jpg',
          refreshed: false,
          human_geometry_kept: 0,
          detector_errors: [
            { detector: 1, model: 'coarse_model', error: 'DEADLINE_EXCEEDED after 30s' },
          ],
        },
      ],
    });
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg')],
        config: resolveIngestConfig(servedIngestConfig()),
      },
    });
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Start')
      ?.click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        target.querySelector('[data-testid="ingest-secondary-failures"]')?.textContent,
      ).toContain('detector failed 1');
    });
    expect(target.textContent).toContain(
      'detector coarse_model failed: DEADLINE_EXCEEDED after 30s',
    );
    expect(target.textContent).not.toContain('secondary detector');
  });

  it('shows the served embedding totals and the not-embedded files', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockResolvedValue({
      status: 'success',
      summary: {
        successful: 1,
        duplicates: 0,
        failed: 0,
        crops_indexed: 5,
        n_embedded: 3,
        n_not_embedded: 2,
        n_embed_failed: 1,
        n_filtered: 4,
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
          image_path: 'upload/a.jpg',
          imohash: 'h',
          n_crops: 5,
          n_regions: 0,
          n_embedded: 3,
          n_not_embedded: 2,
          n_embed_failed: 1,
          n_filtered: 4,
          detector_errors: [],
          error: null,
          error_kind: null,
          source_identifier: 'upload/a.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
      ],
    });
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg')],
        config: resolveIngestConfig(servedIngestConfig()),
      },
    });
    flushSync();
    [...target.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Start')
      ?.click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        target.querySelector('[data-testid="ingest-embedding-totals"]'),
      ).not.toBeNull();
    });
    const totals = target.querySelector(
      '[data-testid="ingest-embedding-totals"]',
    )!.textContent!;
    expect(totals).toContain('embedded 3');
    expect(totals).toContain('not embedded 2');
    expect(totals).toContain('encoder failed 1');
    expect(totals).toContain('filtered out 4');
    expect(
      target.querySelector('[data-testid="ingest-not-embedded-chip"]'),
    ).not.toBeNull();
    expect(target.textContent).toContain('embedded 3 / not embedded 2');
  });

  describe('the upload function follows the served upload.direct', () => {
    const answer: CurationBatchIngestResponse = {
      status: 'partial',
      summary: {
        successful: 0,
        duplicates: 0,
        failed: 1,
        crops_indexed: 0,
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
          status: 'failed',
          image_id: '',
          image_path: 'upload/a.jpg',
          imohash: '',
          n_crops: 0,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: 'decode failed',
          error_kind: 'decode_failed',
          source_identifier: 'upload/a.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
      ],
    };

    async function runPanel(direct: boolean): Promise<void> {
      vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
      vi.mocked(ingestUpload).mockResolvedValue(answer);
      vi.mocked(directUpload).mockResolvedValue(answer);
      const base = servedIngestConfig();
      instance = mount(IngestRunPanel, {
        target,
        props: {
          files: [mkFile('a.jpg')],
          config: resolveIngestConfig({
            ...base,
            upload: { ...base.upload, direct },
          }),
        },
      });
      flushSync();
      [...target.querySelectorAll('button')]
        .find((b) => b.textContent?.trim() === 'Start')
        ?.click();
      await vi.waitFor(() => {
        flushSync();
        expect(target.textContent).toContain('decode failed');
      });
    }

    it('calls ingestUpload when direct is false', async () => {
      await runPanel(false);
      expect(ingestUpload).toHaveBeenCalledTimes(1);
      expect(directUpload).not.toHaveBeenCalled();
    });

    it('calls the direct upload when direct is true and shows the same results', async () => {
      await runPanel(true);
      expect(directUpload).toHaveBeenCalledTimes(1);
      expect(ingestUpload).not.toHaveBeenCalled();
      expect(target.textContent).toContain('decode failed');
    });
  });
});

describe('IngestRunPanel, a run that did not send everything', () => {
  const config = resolveIngestConfig(servedIngestConfig());

  function button(label: string): HTMLButtonElement | undefined {
    return [...target.querySelectorAll('button')].find(
      (b) => b.textContent?.trim() === label,
    );
  }

  function start(files: IngestFile[]): void {
    instance = mount(IngestRunPanel, { target, props: { files, config } });
    flushSync();
    button('Start')!.click();
  }

  afterEach(() => {
    projectsStore.current = null;
  });

  it('says why, lists the unsent files and offers Retry', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockRejectedValue(new TypeError('Failed to fetch'));
    start([mkFile('a.jpg'), mkFile('b.jpg')]);

    await vi.waitFor(() => {
      flushSync();
      expect(
        target.querySelector('[data-testid="ingest-run-error"]')?.textContent,
      ).toContain('2 files were not sent: The server could not be reached');
    });
    expect(target.textContent).toContain('not sent 2');
    expect(button('Not sent (2)')).toBeDefined();
    // The run lands on the tab that has the rows.
    expect(target.textContent).toContain('upload/a.jpg');
    expect(button('Retry')).toBeDefined();
  });

  it('shows the bytes of the batch in flight', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    let report: ((fraction: number) => void) | undefined;
    vi.mocked(ingestUpload).mockImplementation((_req, _signal, onProgress) => {
      report = onProgress;
      return new Promise(() => {});
    });
    start([{ ...mkFile('a.mp4'), size: 4_000_000 }]);
    await vi.waitFor(() => expect(report).toBeTypeOf('function'));
    report!(0.25);
    flushSync();

    const bar = target.querySelector('[role="progressbar"]')!;
    expect(bar.getAttribute('aria-valuenow')).toBe('25');
    expect(
      target.querySelector('[data-testid="ingest-progress-text"]')!.textContent,
    ).toContain('1.0 MB of 4.0 MB sent');

    report!(1);
    flushSync();
    expect(
      target.querySelector('[data-testid="ingest-progress-text"]')!.textContent,
    ).toContain('Waiting for the server to read it.');
  });

  it('offers no Retry while paused: it would drop the files still queued', async () => {
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload)
      .mockReset()
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
      .mockRejectedValue(new ApiError(503, 'x', { detail: 'detector not configured' }));
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg'), mkFile('b.jpg'), mkFile('c.jpg')],
        config: { ...config, uploadMaxImages: 1 },
      },
    });
    flushSync();
    button('Start')!.click();

    await vi.waitFor(() => {
      flushSync();
      expect(button('Resume')).toBeDefined();
      expect(target.textContent).toContain('not sent 1');
    });
    expect(button('Retry')).toBeUndefined();
  });

  it("speaks of photos, not crops, to a library's owner and links to Photos", async () => {
    projectsStore.current = testProject({ slug: 'holiday', kind: 'library' });
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    vi.mocked(ingestUpload).mockResolvedValue({
      status: 'success',
      summary: { successful: 1, crops_indexed: 4, n_embedded: 4 },
      results: [
        {
          status: 'success',
          image_path: 'upload/a.jpg',
          source_identifier: 'upload/a.jpg',
          n_crops: 4,
        },
      ],
    } as unknown as CurationBatchIngestResponse);
    const info = vi.spyOn(toastStore, 'info');
    start([mkFile('a.jpg')]);

    await vi.waitFor(() => {
      flushSync();
      expect(target.querySelector('[data-testid="ingest-see-photos"]')).not.toBeNull();
    });
    expect(info).toHaveBeenCalledWith('Upload started (1 photo)');
    expect(
      target.querySelector('[data-testid="ingest-see-photos"]')!.getAttribute('href'),
    ).toBe('/p/holiday/library');
    expect(target.textContent).toContain('added 1');
    expect(button('Added (1)')).toBeDefined();
    expect(target.textContent).not.toContain('crops');
    expect(target.textContent).not.toContain('embedded');
    expect(target.textContent).not.toContain('Source tag');
    expect(target.textContent).not.toContain('Identifier prefix');
  });
});

describe('IngestRunPanel while the server gets its models ready', () => {
  it('says calmly that the upload goes on by itself, with Pause and Cancel and no Resume', async () => {
    vi.mocked(getProcessing).mockResolvedValue(processingView());
    vi.mocked(ingestPathLookup).mockResolvedValue({ known_paths: {} });
    const refusal = new ApiError(503, 'x', {
      code: 'engine_unavailable',
      detail: 'models still loading (4 of 5 READY): pe_image_encoder (LOADING)',
      models: { ready: 4, required: 5, not_ready: [] },
    });
    refusal.retryAfterSeconds = 5;
    vi.mocked(ingestUpload).mockRejectedValue(refusal);
    instance = mount(IngestRunPanel, {
      target,
      props: {
        files: [mkFile('a.jpg')],
        config: resolveIngestConfig(servedIngestConfig()),
      },
    });
    flushSync();
    const button = (name: string) =>
      [...target.querySelectorAll('button')].find((b) => b.textContent?.trim() === name);
    button('Start')!.click();
    await vi.waitFor(() =>
      expect(
        target.querySelector('[data-testid="ingest-run-waiting"]')?.textContent?.trim(),
      ).toBe(
        'The server is still getting its photo models ready. Your upload goes on by itself.',
      ),
    );
    expect(button('Pause')).toBeDefined();
    expect(button('Resume')).toBeUndefined();
    expect(target.textContent).not.toContain('LOADING');
    expect(target.querySelector('[role="alert"]')).toBeNull();
    button('Cancel')!.click();
  });
});
