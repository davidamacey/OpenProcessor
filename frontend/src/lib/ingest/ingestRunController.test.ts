import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';
import type {
  IngestPathLookupResponse,
  IngestUploadRequest,
} from '$lib/ingest/clientTypes';
import type { IngestFile } from './fileSource';
import { resolveIngestConfig } from './ingestConfig';
import { servedIngestConfig } from '$lib/test/fixtures/ingestConfig';
import { toastStore } from '$stores/toast.svelte';
import { createIngestRun, type IngestRunDeps } from './ingestRunController.svelte';

function mkFile(id: string, size = 10): IngestFile {
  return {
    id,
    relPath: id,
    file: new File(['x'.repeat(size)], id.split('/').pop()!),
    size,
  };
}

function successResponse(identifiers: string[]): CurationBatchIngestResponse {
  return {
    status: 'success',
    summary: {
      successful: identifiers.length,
      duplicates: 0,
      failed: 0,
      crops_indexed: identifiers.length,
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
    results: identifiers.map((image_path) => ({
      status: 'success',
      image_id: `img-${image_path}`,
      image_path,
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
      source_identifier: image_path,
      refreshed: false,
      human_geometry_kept: 0,
    })),
  };
}

function deferred<T>() {
  let resolve!: (v: T) => void;
  let reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const config = resolveIngestConfig(servedIngestConfig());

function baseDeps(overrides: Partial<IngestRunDeps> = {}): IngestRunDeps {
  return {
    lookup: vi.fn(async (): Promise<IngestPathLookupResponse> => ({ known_paths: {} })),
    upload: vi.fn(async (req) => successResponse(req.identifiers)),
    config,
    concurrency: 2,
    ...overrides,
  };
}

describe('createIngestRun — skipped stages', () => {
  it("sends the run's skip list with every chunk", async () => {
    const upload = vi.fn(async (req: IngestUploadRequest) =>
      successResponse(req.identifiers),
    );
    const run = createIngestRun(baseDeps({ upload, concurrency: 1 }));
    await run.start([mkFile('a.jpg'), mkFile('b.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
      stages: { faces: false },
    });
    expect(upload.mock.calls.length).toBeGreaterThan(0);
    for (const [req] of upload.mock.calls) expect(req.stages).toEqual({ faces: false });
  });

  it('leaves the field out when nothing is skipped', async () => {
    const upload = vi.fn(async (req: IngestUploadRequest) =>
      successResponse(req.identifiers),
    );
    const run = createIngestRun(baseDeps({ upload }));
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(upload.mock.calls[0]![0]).not.toHaveProperty('stages');
  });
});

describe('createIngestRun — prefilter', () => {
  it('skips files whose identifier the server already knows', async () => {
    const lookup = vi.fn(async (): Promise<IngestPathLookupResponse> => ({
      known_paths: { 'src/a.jpg': 'img-1' },
    }));
    const upload = vi.fn(async (req) => successResponse(req.identifiers));
    const run = createIngestRun(baseDeps({ lookup, upload }));
    await run.start([mkFile('a.jpg'), mkFile('b.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: false,
    });
    expect(run.totals.skipped_known).toBe(1);
    expect(run.results.get('a.jpg')?.kind).toBe('skipped');
    // Only the non-skipped file was ever uploaded.
    const sentIds = (
      upload.mock.calls as unknown as { identifiers: string[] }[][]
    ).flatMap((c) => c[0]!.identifiers);
    expect(sentIds).toEqual(['src/b.jpg']);
  });

  it('continues (relying on server dedup) when the lookup call fails', async () => {
    const lookup = vi.fn().mockRejectedValue(new Error('network down'));
    const upload = vi.fn(async (req) => successResponse(req.identifiers));
    const run = createIngestRun(baseDeps({ lookup, upload }));
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: false,
    });
    expect(run.state).toBe('done');
    expect(run.totals.successful).toBe(1);
  });

  it('skipLookup bypasses the lookup call entirely', async () => {
    const lookup = vi.fn();
    const upload = vi.fn(async (req) => successResponse(req.identifiers));
    const run = createIngestRun(baseDeps({ lookup, upload }));
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(lookup).not.toHaveBeenCalled();
    expect(run.totals.successful).toBe(1);
  });
});

describe('createIngestRun — concurrency', () => {
  it('never runs more than `concurrency` uploads at once', async () => {
    let inFlight = 0;
    let maxInFlight = 0;
    const gates = [
      deferred<void>(),
      deferred<void>(),
      deferred<void>(),
      deferred<void>(),
    ];
    let call = 0;
    const upload = vi.fn(async (req) => {
      inFlight++;
      maxInFlight = Math.max(maxInFlight, inFlight);
      const gate = gates[call++]!;
      await gate.promise;
      inFlight--;
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 2,
        config: { ...config, uploadMaxImages: 1 },
      }),
    );
    const files = Array.from({ length: 4 }, (_, i) => mkFile(`f${i}.jpg`));
    const startP = run.start(files, {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    // Let the two allowed workers reach `upload`.
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(inFlight).toBeLessThanOrEqual(2);
    gates[0]!.resolve();
    gates[1]!.resolve();
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    gates[2]!.resolve();
    gates[3]!.resolve();
    await startP;
    expect(maxInFlight).toBeLessThanOrEqual(2);
    expect(run.totals.successful).toBe(4);
  });
});

describe('createIngestRun — pause/resume/cancel', () => {
  it('pause stops new dispatch while an in-flight chunk finishes; resume continues', async () => {
    const gate = deferred<void>();
    let uploadCalls = 0;
    const upload = vi.fn(async (req) => {
      uploadCalls++;
      if (uploadCalls === 1) await gate.promise;
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
        config: { ...config, uploadMaxImages: 1 },
      }),
    );
    const files = [mkFile('a.jpg'), mkFile('b.jpg')];
    const startP = run.start(files, {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    await vi.waitFor(() => expect(run.state).toBe('uploading'));
    run.pause();
    expect(run.state).toBe('paused');
    gate.resolve();
    // Give the in-flight chunk a chance to finish; it must NOT start
    // chunk 2 while paused.
    await new Promise((r) => setTimeout(r, 10));
    expect(uploadCalls).toBe(1);
    run.resume();
    await startP;
    expect(uploadCalls).toBe(2);
    expect(run.state).toBe('done');
    expect(run.totals.successful).toBe(2);
  });

  it('cancel aborts and marks unsent files not_sent', async () => {
    const gate = deferred<void>();
    gate.promise.catch(() => {});
    const upload = vi.fn(async (req) => {
      await gate.promise.catch(() => {});
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
        config: { ...config, uploadMaxImages: 1 },
      }),
    );
    const files = [mkFile('a.jpg'), mkFile('b.jpg')];
    const startP = run.start(files, {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    await vi.waitFor(() => expect(upload).toHaveBeenCalled());
    run.cancel();
    gate.reject(new DOMException('Aborted', 'AbortError'));
    await startP;
    expect(run.state).toBe('cancelled');
    expect(run.results.get('b.jpg')?.kind).toBe('not_sent');
  });
});

describe('createIngestRun — response handling', () => {
  it('maps success/duplicate/failed results back to their files', async () => {
    const upload = vi.fn(async (): Promise<CurationBatchIngestResponse> => ({
      status: 'partial',
      summary: {
        successful: 1,
        duplicates: 1,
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
          image_path: 'src/a.jpg',
          imohash: 'h',
          n_crops: 3,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: null,
          error_kind: null,
          source_identifier: 'src/a.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
        {
          status: 'duplicate',
          image_id: 'img-2',
          image_path: 'src/b.jpg',
          imohash: 'h2',
          n_crops: 0,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: null,
          error_kind: null,
          source_identifier: 'src/b.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
        {
          status: 'failed',
          image_id: '',
          image_path: 'src/c.jpg',
          imohash: '',
          n_crops: 0,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: 'decode error',
          error_kind: 'decode_failed',
          source_identifier: 'src/c.jpg',
          refreshed: false,
          human_geometry_kept: 0,
        },
      ],
    }));
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 3,
      }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg'), mkFile('c.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.results.get('a.jpg')).toMatchObject({ kind: 'ingested', n_crops: 3 });
    expect(run.results.get('b.jpg')).toMatchObject({ kind: 'duplicate' });
    expect(run.results.get('c.jpg')).toMatchObject({
      kind: 'failed',
      error: 'decode error',
      error_kind: 'decode_failed',
    });
    expect(run.totals).toMatchObject({
      successful: 1,
      duplicates: 1,
      failed: 1,
      crops_indexed: 3,
    });
  });

  it('maps a byte-upload result by source_identifier, not the server-persisted image_path (BA-1)', async () => {
    const upload = vi.fn(
      async (req: IngestUploadRequest): Promise<CurationBatchIngestResponse> => ({
        status: 'success',
        summary: {
          successful: req.identifiers.length,
          duplicates: 0,
          failed: 0,
          crops_indexed: req.identifiers.length,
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
        results: req.identifiers.map((identifier, i) => ({
          status: 'success' as const,
          image_id: `img-${i}`,
          // The server-persisted, content-addressed path -- deliberately
          // NOT equal to the identifier the client sent.
          image_path: `/data/uploads/ab/ab12${i}.jpg`,
          imohash: `ab12${i}`,
          n_crops: 1,
          n_regions: 0,
          n_embedded: 0,
          n_not_embedded: 0,
          n_embed_failed: 0,
          n_filtered: 0,
          detector_errors: [],
          error: null,
          error_kind: null,
          source_identifier: identifier,
          refreshed: false,
          human_geometry_kept: 0,
        })),
      }),
    );
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.results.get('a.jpg')).toMatchObject({
      kind: 'ingested',
      image_id: 'img-0',
    });
  });

  it('falls back to request order for an in-batch byte-identical duplicate served with source_identifier: null', async () => {
    // A live backend bug: the second copy of a byte-identical pair
    // uploaded in the same chunk comes back with source_identifier: null
    // (and no rewritten image_path either, since it's a duplicate — the
    // server never persisted new bytes for it). Without the request-order
    // fallback this row can't be matched to either file by identifier and
    // both would misreport as "no result returned" for the second file.
    const upload = vi.fn(
      async (req: IngestUploadRequest): Promise<CurationBatchIngestResponse> => ({
        status: 'partial',
        summary: {
          successful: 1,
          duplicates: 1,
          failed: 0,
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
            image_id: 'img-a',
            image_path: '/data/uploads/ab/ab120.jpg',
            imohash: 'dupe-hash',
            n_crops: 3,
            n_regions: 0,
            n_embedded: 0,
            n_not_embedded: 0,
            n_embed_failed: 0,
            n_filtered: 0,
            detector_errors: [],
            error: null,
            error_kind: null,
            source_identifier: req.identifiers[0]!,
            refreshed: false,
            human_geometry_kept: 0,
          },
          {
            status: 'duplicate',
            image_id: 'img-a',
            image_path: '/data/uploads/ab/ab120.jpg',
            imohash: 'dupe-hash',
            n_crops: 0,
            n_regions: 0,
            n_embedded: 0,
            n_not_embedded: 0,
            n_embed_failed: 0,
            n_filtered: 0,
            detector_errors: [],
            error: null,
            error_kind: null,
            // The live-backend bug this fallback defends against.
            source_identifier: null,
            refreshed: false,
            human_geometry_kept: 0,
          },
        ],
      }),
    );
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.results.get('a.jpg')).toMatchObject({ kind: 'ingested', n_crops: 3 });
    expect(run.results.get('b.jpg')).toMatchObject({
      kind: 'duplicate',
      image_id: 'img-a',
    });
    expect(run.totals).toMatchObject({ successful: 1, duplicates: 1, failed: 0 });
  });

  it('auto-pauses on a served 503 and shows the served detail', async () => {
    let calls = 0;
    const upload = vi.fn(async (req) => {
      calls++;
      if (calls === 1) {
        throw new ApiError(503, 'x', { detail: 'detector not configured' });
      }
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    const files = [mkFile('a.jpg')];
    const startP = run.start(files, {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    await vi.waitFor(() => expect(run.state).toBe('paused'));
    expect(run.pauseReason).toBe('detector not configured');
    run.resume();
    await startP;
    expect(run.state).toBe('done');
    expect(run.totals.successful).toBe(1);
  });

  describe('a 503 that says when to try again', () => {
    const opts = { source: 'src', identifierPrefix: 'src/', skipLookup: true };

    function notReady(body: Record<string, unknown>, seconds = 5): ApiError {
      const e = new ApiError(503, 'x', body);
      e.retryAfterSeconds = seconds;
      return e;
    }
    const loading = () =>
      notReady({
        code: 'engine_unavailable',
        detail: 'models still loading (4 of 5 READY): pe_image_encoder (LOADING)',
        models: { ready: 4, required: 5, not_ready: [] },
      });

    beforeEach(() => void vi.useFakeTimers());
    afterEach(() => void vi.useRealTimers());

    /** A run whose first `refusals` sends are refused while the models load. */
    function refusedRun(refusals: number, concurrency = 1) {
      let calls = 0;
      const upload = vi.fn(async (req: IngestUploadRequest) => {
        if (calls++ < refusals) throw loading();
        return successResponse(req.identifiers);
      });
      return { upload, run: createIngestRun(baseDeps({ upload, concurrency })) };
    }

    it('waits, says so calmly and sends the same photos again by itself', async () => {
      const warn = vi.spyOn(toastStore, 'warn');
      const { upload, run } = refusedRun(2);
      const done = run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(0);

      expect(run.state).toBe('waiting');
      expect(run.waitReason).toBe(
        'The server is still getting its photo models ready. Your upload goes on by itself.',
      );
      expect(run.pauseReason).toBeNull();
      expect(run.totals.failed).toBe(0);

      await vi.advanceTimersByTimeAsync(4_900);
      expect(upload).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(200);
      expect(upload).toHaveBeenCalledTimes(2);
      expect(run.state).toBe('waiting');
      await vi.advanceTimersByTimeAsync(10_000); // the second wait in a row is twice as long
      await done;

      expect(run.state).toBe('done');
      expect(run.waitReason).toBeNull();
      expect(run.totals).toMatchObject({ queued: 1, successful: 1, failed: 0 });
      expect(warn).not.toHaveBeenCalled();
      warn.mockRestore();
    });

    const notLoaded = (card_full: boolean) =>
      notReady({
        code: 'engine_unavailable',
        detail: 'The model my_det could not be loaded: bad weights',
        load_failed: { model: 'my_det', card_full },
      });

    it('pauses with the reason when a model does not load, after one more try', async () => {
      const upload = vi.fn(async (req: IngestUploadRequest) => {
        if (upload.mock.calls.length <= 4) throw notLoaded(false);
        return successResponse(req.identifiers);
      });
      const oneEach = { ...config, uploadMaxImages: 1 };
      const run = createIngestRun(baseDeps({ upload, config: oneEach }));
      const done = run.start([mkFile('a.jpg'), mkFile('b.jpg')], opts);
      await vi.advanceTimersByTimeAsync(0);
      expect(run.state).toBe('waiting');
      expect(run.waitReason).not.toContain('getting its photo models ready');
      await vi.advanceTimersByTimeAsync(5_000);
      expect(run.state).toBe('paused');
      expect(run.pauseReason).toBe('The model my_det could not be loaded: bad weights');
      await vi.advanceTimersByTimeAsync(60 * 60_000);
      expect(upload).toHaveBeenCalledTimes(4);
      run.resume();
      await done;
      expect(run.totals).toMatchObject({ successful: 2, failed: 0 });
    });

    it('waits a while for room on the card and then pauses', async () => {
      const upload = vi.fn(async () => {
        throw notLoaded(true);
      });
      const run = createIngestRun(baseDeps({ upload, concurrency: 1 }));
      void run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(4 * 60_000);
      expect(run.state).toBe('waiting');
      expect(run.waitReason).toContain('no room');
      await vi.advanceTimersByTimeAsync(2 * 60_000);
      expect(run.state).toBe('paused');
      run.cancel();
    });

    it('finishes by itself after a reload of a few minutes', async () => {
      const start = Date.now();
      const upload = vi.fn(async (req: IngestUploadRequest) => {
        if (Date.now() - start < 3 * 60_000) throw loading();
        return successResponse(req.identifiers);
      });
      const run = createIngestRun(baseDeps({ upload, concurrency: 1 }));
      const done = run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(5 * 60_000);
      await done;
      expect(run.state).toBe('done');
    });

    it('does not wait for ever for a server that is never ready', async () => {
      const { run } = refusedRun(Infinity);
      void run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(29 * 60_000);
      expect(run.state).toBe('waiting');
      await vi.advanceTimersByTimeAsync(3 * 60_000);
      expect(run.state).toBe('paused');
      expect(run.pauseReason).toContain('models still loading');
      run.cancel();
    });

    it('keeps every photo when both senders are refused at once', async () => {
      const upload = vi.fn(async (req: IngestUploadRequest) => {
        if (upload.mock.calls.length <= 2) throw loading();
        return successResponse(req.identifiers);
      });
      const oneEach = { ...config, uploadMaxImages: 1 };
      const run = createIngestRun(baseDeps({ upload, config: oneEach }));
      const done = run.start([mkFile('a.jpg'), mkFile('b.jpg'), mkFile('c.jpg')], opts);
      await vi.advanceTimersByTimeAsync(5_000);
      await done;
      expect(run.state).toBe('done');
      expect(run.totals.successful).toBe(3);
    });

    /** Every photo fails on its own with `engine_unavailable` for the first `rounds` sends. */
    function photosRefused(rounds: number) {
      return vi.fn(async (req: IngestUploadRequest) => {
        const res = successResponse(req.identifiers);
        if (upload.mock.calls.length > rounds) return res;
        const [first, ...rest] = res.results;
        const failed = {
          status: 'failed',
          error: 'engine',
          error_kind: 'engine_unavailable',
        };
        return { ...res, results: [{ ...first!, ...failed }, ...rest] } as typeof res;
      });
    }
    let upload: ReturnType<typeof photosRefused>;

    it('sends only the photo the engine could not take again', async () => {
      upload = photosRefused(1);
      const run = createIngestRun(baseDeps({ upload, concurrency: 1 }));
      const done = run.start([mkFile('a.jpg'), mkFile('b.jpg')], opts);
      await vi.advanceTimersByTimeAsync(0);
      expect(run.state).toBe('waiting');
      expect(run.totals).toMatchObject({ successful: 1, failed: 0 });
      await vi.advanceTimersByTimeAsync(5_000);
      await done;
      expect(upload.mock.calls.map(([req]) => req.identifiers)).toEqual([
        ['src/a.jpg', 'src/b.jpg'],
        ['src/a.jpg'],
      ]);
      expect(run.totals).toMatchObject({ successful: 2, failed: 0 });
      expect(run.totals.uploaded_bytes).toBe(run.totals.queued_bytes);
    });

    it('shows a photo as failed when the engine never takes it', async () => {
      upload = photosRefused(99);
      const run = createIngestRun(baseDeps({ upload, concurrency: 1 }));
      const done = run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(10 * 60_000);
      await done;
      expect(upload).toHaveBeenCalledTimes(7);
      expect(run.results.get('a.jpg')).toMatchObject({
        kind: 'failed',
        error_kind: 'engine_unavailable',
      });
    });

    it('can be paused and resumed while it waits', async () => {
      const { upload, run } = refusedRun(1);
      const done = run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(0);
      run.pause();
      expect(run.state).toBe('paused');
      expect(run.waitReason).toBeNull();
      await vi.advanceTimersByTimeAsync(60_000);
      expect(upload).toHaveBeenCalledTimes(1);
      run.resume();
      await done;
      expect(run.totals.successful).toBe(1);
    });

    it('stops at once on Cancel while it waits', async () => {
      const { upload, run } = refusedRun(9);
      const done = run.start([mkFile('a.jpg')], opts);
      await vi.advanceTimersByTimeAsync(0);
      run.cancel();
      await done;
      await vi.advanceTimersByTimeAsync(60_000);
      expect(run.state).toBe('cancelled');
      expect(run.results.countOf('not_sent')).toBe(1);
      expect(upload).toHaveBeenCalledTimes(1);
    });
  });

  it('halves the chunk once on a backend-style (JSON) 413', async () => {
    let calls = 0;
    const upload = vi.fn(async (req) => {
      calls++;
      if (req.files.length > 1) {
        throw new ApiError(413, 'x', { detail: 'too many images' });
      }
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    const files = [mkFile('a.jpg'), mkFile('b.jpg')];
    await run.start(files, { source: 'src', identifierPrefix: 'src/', skipLookup: true });
    expect(run.state).toBe('done');
    expect(run.totals.successful).toBe(2);
    expect(calls).toBeGreaterThan(1);
  });

  it('marks a single-file chunk failed with error_kind too_large on a persistent backend-style 413', async () => {
    const upload = vi.fn(async () => {
      throw new ApiError(413, 'x', { detail: 'single image exceeds the byte limit' });
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.results.get('a.jpg')).toMatchObject({
      kind: 'failed',
      error: 'single image exceeds the byte limit',
      error_kind: 'too_large',
    });
  });

  it('stops the run on an nginx-style (HTML) 413, never retrying', async () => {
    const upload = vi.fn(async () => {
      throw new ApiError(413, 'x', '<html>413 Request Entity Too Large</html>');
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.state).toBe('error');
    expect(run.errorReason).toMatch(/OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB/);
    expect(upload).toHaveBeenCalledTimes(1);
  });

  it('stops the run on the proxy JSON 413 (code proxy_body_too_large), never halving the chunk', async () => {
    const upload = vi.fn(async () => {
      throw new ApiError(413, 'x', {
        detail: 'File too large. Maximum: 256MB',
        max_file_size_mb: 256,
        code: 'proxy_body_too_large',
        request_id: 'r1',
      });
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.state).toBe('error');
    expect(run.errorReason).toMatch(/OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB/);
    expect(upload).toHaveBeenCalledTimes(1);
  });

  it('marks a 422 chunk failed with the served detail', async () => {
    const upload = vi.fn(async () => {
      throw new ApiError(422, 'x', { detail: 'image_paths length mismatch' });
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 1,
      }),
    );
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.results.get('a.jpg')).toMatchObject({
      kind: 'failed',
      error: 'image_paths length mismatch',
    });
  });
});

describe('createIngestRun — retry failed', () => {
  it('resends only failed and not-sent files', async () => {
    let calls = 0;
    const upload = vi.fn(async (req) => {
      calls++;
      if (calls === 1) {
        return {
          status: 'partial' as const,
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
              status: 'success' as const,
              image_id: 'img-1',
              image_path: 'src/a.jpg',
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
              source_identifier: 'src/a.jpg',
              refreshed: false,
              human_geometry_kept: 0,
            },
            {
              status: 'failed' as const,
              image_id: '',
              image_path: 'src/b.jpg',
              imohash: '',
              n_crops: 0,
              n_regions: 0,
              n_embedded: 0,
              n_not_embedded: 0,
              n_embed_failed: 0,
              n_filtered: 0,
              detector_errors: [],
              error: 'transient',
              error_kind: 'detector_infer',
              source_identifier: 'src/b.jpg',
              refreshed: false,
              human_geometry_kept: 0,
            },
          ],
        };
      }
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({
        lookup: vi.fn(async () => ({ known_paths: {} })),
        upload,
        concurrency: 2,
      }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: true,
    });
    expect(run.results.get('b.jpg')?.kind).toBe('failed');
    await run.retryFailed();
    const secondCallIds = (
      upload.mock.calls[1] as unknown as [{ identifiers: string[] }]
    )[0].identifiers;
    expect(secondCallIds).toEqual(['src/b.jpg']);
    expect(run.results.get('b.jpg')?.kind).toBe('ingested');
  });
});

describe('createIngestRun - embedding counts (v0.4.0)', () => {
  it('sums the served embedding counts and keeps them per file', async () => {
    const upload = vi.fn(async (req: IngestUploadRequest) => {
      const res = successResponse(req.identifiers);
      res.summary = {
        ...res.summary,
        n_embedded: 3,
        n_not_embedded: 2,
        n_embed_failed: 1,
        n_filtered: 4,
      };
      res.results[0] = {
        ...res.results[0]!,
        n_embedded: 3,
        n_not_embedded: 2,
        n_embed_failed: 1,
        n_filtered: 4,
      };
      return res;
    });
    const run = createIngestRun(baseDeps({ upload }));
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: '',
      skipLookup: true,
    });
    expect(run.totals.n_embedded).toBe(3);
    expect(run.totals.n_not_embedded).toBe(2);
    expect(run.totals.n_embed_failed).toBe(1);
    expect(run.totals.n_filtered).toBe(4);
    const r = run.results.get('a.jpg')!;
    expect([r.n_embedded, r.n_not_embedded, r.n_embed_failed]).toEqual([3, 2, 1]);
    expect(run.results.countNotEmbedded()).toBe(1);
  });
});

const RUN_OPTS = { source: 'src', identifierPrefix: 'src/', skipLookup: true };

describe('createIngestRun - a run that did not send everything', () => {
  const oneFilePerChunk = { ...config, uploadMaxImages: 1 };

  it.each([
    [
      'the network drops',
      new TypeError('Failed to fetch'),
      'The server could not be reached',
    ],
    [
      'the session ends',
      new ApiError(401, 'x', {
        detail: { error: 'session_expired', message: 'Sign in again.' },
      }),
      'Sign in again.',
    ],
    [
      'the server fails',
      new ApiError(500, 'x', { detail: 'internal error' }),
      'internal error',
    ],
  ])('does not end as complete when %s, and says why', async (_name, error, why) => {
    let calls = 0;
    const upload = vi.fn(async (req: IngestUploadRequest) => {
      if (++calls > 1) throw error;
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({ upload, concurrency: 1, config: oneFilePerChunk }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg'), mkFile('c.jpg')], RUN_OPTS);

    expect(run.state).toBe('error');
    expect(run.errorReason).toContain('2 files were not sent');
    expect(run.errorReason).toContain(why);
    expect(run.results.get('b.jpg')).toMatchObject({ kind: 'not_sent' });
    expect(run.results.get('c.jpg')?.error).toContain(why);
  });

  it('retries the unsent files, clears the reason and keeps the counts consistent', async () => {
    let down = true;
    const upload = vi.fn(async (req: IngestUploadRequest) => {
      if (down) throw new TypeError('Failed to fetch');
      return successResponse(req.identifiers);
    });
    const run = createIngestRun(
      baseDeps({ upload, concurrency: 1, config: oneFilePerChunk }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg')], RUN_OPTS);
    expect(run.state).toBe('error');

    down = false;
    await run.retryFailed();
    expect(run.state).toBe('done');
    expect(run.errorReason).toBeNull();
    expect(run.totals.queued).toBe(2);
    expect(run.totals.successful).toBe(2);
    expect(run.totals.queued_bytes).toBe(20);
    expect(run.totals.uploaded_bytes).toBe(20);
  });

  it("counts every file the proxy's refusal left behind", async () => {
    const upload = vi.fn(async () => {
      throw new ApiError(413, 'x', '<html>413 Request Entity Too Large</html>');
    });
    const run = createIngestRun(
      baseDeps({ upload, concurrency: 1, config: oneFilePerChunk }),
    );
    await run.start([mkFile('a.jpg'), mkFile('b.jpg'), mkFile('c.jpg')], RUN_OPTS);
    expect(run.state).toBe('error');
    expect(run.results.countOf('not_sent')).toBe(3);
    expect(run.errorReason).toContain('3 files were not sent');
  });
});

describe('createIngestRun - the upload limit', () => {
  it('names the limit, and the size of the file over it', async () => {
    const run = createIngestRun(
      baseDeps({ config: { ...config, uploadMaxBytes: 5_000_000 } }),
    );
    const big = { ...mkFile('big.mp4'), size: 12_300_000 };
    await run.start([big], RUN_OPTS);
    expect(run.results.get('big.mp4')?.error).toContain('5.0 MB');
    expect(run.results.get('big.mp4')?.error).toContain('12.3 MB');
  });
});

describe('createIngestRun - progress inside a batch', () => {
  it('counts the bytes of the batch in flight as they are sent', async () => {
    const gate = deferred<void>();
    let report: ((fraction: number) => void) | undefined;
    const upload: IngestRunDeps['upload'] = async (req, _signal, onProgress) => {
      report = onProgress;
      await gate.promise;
      return successResponse(req.identifiers);
    };
    const run = createIngestRun(baseDeps({ upload }));
    const done = run.start([mkFile('a.jpg', 100), mkFile('b.jpg', 300)], RUN_OPTS);
    await vi.waitFor(() => expect(report).toBeTypeOf('function'));

    expect(run.totals.queued_bytes).toBe(400);
    report!(0.5);
    expect(run.totals.uploaded_bytes).toBe(200);
    report!(1);
    expect(run.totals.uploaded_bytes).toBe(400);
    gate.resolve();
    await done;
    expect(run.totals.uploaded_bytes).toBe(400);
  });

  it('takes back the bytes of a batch that did not arrive', async () => {
    const upload: IngestRunDeps['upload'] = async (_req, _signal, onProgress) => {
      onProgress?.(0.5);
      throw new TypeError('Failed to fetch');
    };
    const run = createIngestRun(baseDeps({ upload }));
    await run.start([mkFile('a.jpg', 100)], RUN_OPTS);
    expect(run.totals.uploaded_bytes).toBe(0);
  });
});

describe('createIngestRun - the toasts of a library upload', () => {
  async function toasts(
    photoWords: boolean,
    known: Record<string, string> = {},
  ): Promise<string> {
    const info = vi.spyOn(toastStore, 'info');
    const run = createIngestRun(
      baseDeps({ lookup: vi.fn(async () => ({ known_paths: known })) }),
    );
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: false,
      photoWords,
    });
    const said = info.mock.calls.map((c) => c[0]).join(' | ');
    info.mockRestore();
    return said;
  }

  it('says how many photos were started', async () => {
    expect(await toasts(true)).toBe('Upload started (1 photo)');
    expect(await toasts(false)).toBe('Upload started (1 image queued)');
  });

  it('says they are already in the library, and names the tab that lists them', async () => {
    const known = { 'src/a.jpg': 'img-1' };
    expect(await toasts(true, known)).toBe(
      'Nothing to upload: 1 already in your library (see the Already there tab)',
    );
    expect(await toasts(false, known)).toBe(
      'Nothing to upload: 1 already indexed (see the Skipped tab)',
    );
  });
});

describe("createIngestRun - a known file's row", () => {
  it.each([
    [true, 'already in your library'],
    [false, 'already indexed'],
  ])('reads as photos=%s: %s', async (photoWords, reason) => {
    const lookup = vi.fn(async () => ({ known_paths: { 'src/a.jpg': 'img-1' } }));
    const run = createIngestRun(baseDeps({ lookup }));
    await run.start([mkFile('a.jpg')], {
      source: 'src',
      identifierPrefix: 'src/',
      skipLookup: false,
      photoWords,
    });
    expect(run.results.get('a.jpg')).toMatchObject({ kind: 'skipped', error: reason });
  });
});
