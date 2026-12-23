/**
 * `/ingest`'s run state machine — the only place upload concurrency
 * lives. Factory-function convention, matching `clusterController`/
 * `reviewController` (Ingest UI plan
 * §A.4).
 *
 * States: `idle → enumerating → prefiltering → uploading ⇄ (paused | waiting) →
 * (done | cancelled | error)`, where `error` is a run that ended with
 * files not sent. `waiting` is a 503 with `Retry-After` (the models are loading, the
 * engine or the database is busy): nothing of the chunk was stored, so the run sends it
 * again by itself until the server takes it, or pauses with the server's reason when a model does not
 * load or the wait gets too long (`serverPatience.ts`). `enumerating` is owned by the caller (file-picker/drop
 * collection happens before `start()`); this controller's own state
 * starts at `prefiltering`.
 *
 * **Plan deviation (recorded per CLAUDE.md's "trust the code" rule):**
 * the plan's §A.4 table describes a nginx-style 413 as carrying an HTML
 * body with `ApiError.detail == null`. `api.ts`'s `errorDetail()` does
 * not do that — it returns the raw HTML *text* as `detail` when the body
 * isn't JSON (any string body sets `raw = body` unconditionally), so a
 * nginx 413 has a non-null but nonsensical `detail`, indistinguishable
 * from a backend 413's `detail` by string content alone. The actual
 * distinguishing signal, verified by reading `apiFetch`, is `e.body`'s
 * *type*: a backend 413 parses as JSON (`typeof e.body === 'object'`); an
 * nginx 413 fails `res.json()` and falls back to `res.text()`
 * (`typeof e.body === 'string'`). This controller keys off `e.body`'s
 * type instead of `e.detail === null`. The proxy's refusal is now JSON too
 * (nginx.conf `@request_too_large`); its `code` (`PROXY_BODY_TOO_LARGE_CODE`)
 * marks it, the backend's own 413 has none.
 */

import { MaintenanceError } from '$lib/api';
import { ApiError, apiErrorText } from '$lib/api_errors';
import type { UploadProgress } from '$lib/api_xhr';
import { formatBytes } from '$lib/format/bytes';
import { plural } from '$lib/format/plural';
import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';
import type { StageSkips } from '$lib/processing/skipStages';
import type {
  IngestPathLookupResponse,
  IngestUploadRequest,
} from '$lib/ingest/clientTypes';
import type { IngestFile } from './fileSource';
import {
  chunkForLookup,
  isOversize,
  planChunks,
  type OversizeFile,
} from './uploadPlanner';
import { PROXY_BODY_TOO_LARGE_CODE, type ResolvedIngestConfig } from './ingestConfig';
import { createIngestResults, type IngestResults } from './ingestResults.svelte';
import { createServerPatience, ENGINE_NOT_READY, SERVER_BUSY } from './serverPatience';
import { toastStore } from '$stores/toast.svelte';

export type IngestRunState =
  | 'idle'
  | 'prefiltering'
  | 'uploading'
  | 'waiting'
  | 'paused'
  | 'done'
  | 'cancelled'
  | 'error';

export interface IngestTotals {
  queued: number;
  skipped_known: number;
  /** Bytes of the queued files. */
  queued_bytes: number;
  /** Bytes of the files the server has answered for, plus what has been sent of those in flight. */
  uploaded_bytes: number;
  successful: number;
  duplicates: number;
  failed: number;
  crops_indexed: number;
  /** Sum of the served `summary.detector_failures`. */
  detector_failures: number;
  /** v0.4.0: sums of the served per-image embedding counts. */
  n_embedded: number;
  n_not_embedded: number;
  n_embed_failed: number;
  n_filtered: number;
}

export interface IngestRunStartOpts {
  stages?: StageSkips;
  source: string;
  identifierPrefix: string;
  skipLookup: boolean;
  /** A library upload: the toasts speak of photos. */
  photoWords?: boolean;
}

export interface IngestRunDeps {
  lookup: (ids: string[], signal?: AbortSignal) => Promise<IngestPathLookupResponse>;
  upload: (
    req: IngestUploadRequest,
    signal?: AbortSignal,
    onProgress?: UploadProgress,
  ) => Promise<CurationBatchIngestResponse>;
  config: ResolvedIngestConfig;
  /** Default 2 — see §A.4: the browser allows 6 connections/origin and
   *  the page still has to poll status/drain/health. */
  concurrency?: number;
  onChunkDone?: () => void;
}

export interface IngestRun {
  readonly state: IngestRunState;
  readonly totals: IngestTotals;
  readonly results: IngestResults;
  /** Set while `state === 'paused'` from a served 503, else `null`. */
  readonly pauseReason: string | null;
  /** Set while `state === 'waiting'`: what the server is busy with, in plain words. */
  readonly waitReason: string | null;
  /** Set once `state === 'error'`: how many files were not sent, and why. */
  readonly errorReason: string | null;
  start(files: IngestFile[], opts: IngestRunStartOpts): Promise<void>;
  pause(): void;
  resume(): void;
  cancel(): void;
  retryFailed(): Promise<void>;
}

type Chunk = (IngestFile | OversizeFile)[];

const PROXY_REFUSED =
  'Upload rejected by the Cropwright proxy — request larger than ' +
  'OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB';

/** The longest pause between two tries while the server is not ready: each try sends the chunk again. */
const MAX_WAIT_SECONDS = 60;

/** The wait before a photo the server could not take now is sent again; the answer names none. */
const RESEND_SECONDS = 5;
/** How often one photo is sent again by itself: after that it is a failure the person sees. */
const MAX_RESENDS = 6;
/** Per-photo failures that say nothing about the photo (the server's `TRANSIENT_ERROR_KINDS`). */
const TRANSIENT_KINDS: ReadonlySet<string> = new Set([
  'engine_unavailable',
  'database_busy',
  'busy',
  'changed_meanwhile',
]);

const bytesOf = (chunk: Chunk): number => chunk.reduce((n, f) => n + f.size, 0);

function emptyTotals(): IngestTotals {
  return {
    queued: 0,
    skipped_known: 0,
    queued_bytes: 0,
    uploaded_bytes: 0,
    successful: 0,
    duplicates: 0,
    failed: 0,
    crops_indexed: 0,
    detector_failures: 0,
    n_embedded: 0,
    n_not_embedded: 0,
    n_embed_failed: 0,
    n_filtered: 0,
  };
}

export function createIngestRun(deps: IngestRunDeps): IngestRun {
  let state = $state<IngestRunState>('idle');
  const totals = $state<IngestTotals>(emptyTotals());
  const results = createIngestResults();
  let pauseReason = $state<string | null>(null);
  let waitReason = $state<string | null>(null);
  let errorReason = $state<string | null>(null);

  const concurrency = deps.concurrency ?? 2;

  let runOpts: IngestRunStartOpts | null = null;
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- internal id->file lookup, reassigned wholesale (never mutated in place) and never read reactively by a template
  let filesById = new Map<string, IngestFile>();
  let queue: Chunk[] = [];
  let cursor = 0;
  let inFlight = 0;
  let pauseGate: Promise<void> | null = null;
  let releasePauseGate: (() => void) | null = null;
  let waitTimer: ReturnType<typeof setTimeout> | null = null;
  /** Waits in a row with no chunk taken in between; each one doubles the next. */
  let waitsInARow = 0;
  const patience = createServerPatience();
  /** How often each file was sent again after a transient failure of its own. */
  let resends: Partial<Record<string, number>> = {};
  let cancelRequested = false;
  /** The proxy's 413: no later request can succeed, so the workers stop. */
  let proxyRefused = false;
  let abortController = new AbortController();
  const halvedOnce = new WeakSet<object>();

  function identifierFor(f: IngestFile): string {
    return `${runOpts!.identifierPrefix}${f.relPath}`;
  }

  function waitIfPaused(): Promise<void> {
    return pauseGate ?? Promise.resolve();
  }

  function armPauseGate(): void {
    if (pauseGate) return;
    pauseGate = new Promise((resolve) => {
      releasePauseGate = resolve;
    });
  }

  function releasePause(): void {
    releasePauseGate?.();
    pauseGate = null;
    releasePauseGate = null;
  }

  function startPatienceAgain(): void {
    waitsInARow = 0;
    patience.reset();
  }

  function stopWaiting(): void {
    if (waitTimer !== null) clearTimeout(waitTimer);
    waitTimer = null;
    waitReason = null;
  }

  /** Hold every worker for the served `Retry-After` (longer each time in a row), then go on. */
  function waitForServer(words: string, retryAfterSeconds: number): void {
    // The person's own pause stands; the other worker's wait already covers this chunk.
    if (state === 'paused' || waitTimer !== null) return;
    const seconds = Math.min(retryAfterSeconds * 2 ** waitsInARow, MAX_WAIT_SECONDS);
    waitsInARow++;
    state = 'waiting';
    waitReason = words;
    armPauseGate();
    waitTimer = setTimeout(() => {
      stopWaiting();
      state = 'uploading';
      releasePause();
    }, seconds * 1000);
  }

  async function runPrefilter(files: IngestFile[]): Promise<IngestFile[]> {
    if (runOpts!.skipLookup) return files;
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local lookup map consumed synchronously within this function, never stored in reactive state
    const idToFile = new Map(files.map((f) => [identifierFor(f), f]));
    const idChunks = chunkForLookup([...idToFile.keys()], deps.config.pathLookupMax);
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local lookup set consumed synchronously within this function, never stored in reactive state
    const known = new Set<string>();
    for (const chunk of idChunks) {
      try {
        const res = await deps.lookup(chunk, abortController.signal);
        for (const id of Object.keys(res.known_paths)) known.add(id);
      } catch {
        toastStore.warn('pre-check unavailable — relying on server content dedup');
        break;
      }
    }
    const remaining: IngestFile[] = [];
    for (const f of files) {
      const id = identifierFor(f);
      if (known.has(id)) {
        results.set(f.id, {
          identifier: id,
          kind: 'skipped',
          error: runOpts!.photoWords ? 'already in your library' : 'already indexed',
        });
        totals.skipped_known++;
      } else {
        remaining.push(f);
      }
    }
    return remaining;
  }

  function planUploadChunks(files: IngestFile[]): Chunk[] {
    const planned = planChunks(files, {
      maxImages: deps.config.uploadMaxImages,
      maxBytes: deps.config.uploadMaxBytes,
    });
    const chunks: Chunk[] = [];
    for (const chunk of planned) {
      if (chunk.length === 1 && isOversize(chunk[0]!)) {
        const f = chunk[0]!;
        results.set(f.id, {
          identifier: identifierFor(f),
          kind: 'failed',
          error:
            `${formatBytes(f.size)}, larger than this deployment's upload limit of ` +
            formatBytes(deps.config.uploadMaxBytes),
        });
        totals.failed++;
        continue;
      }
      chunks.push(chunk);
    }
    return chunks;
  }

  function enqueue(files: IngestFile[]): void {
    queue = planUploadChunks(files);
    cursor = 0;
    totals.queued += queue.reduce((n, c) => n + c.length, 0);
    totals.queued_bytes += queue.reduce((n, c) => n + bytesOf(c), 0);
  }

  function applyResponse(chunk: Chunk, res: CurationBatchIngestResponse): void {
    // For an upload result `image_path` is the server-persisted path, not
    // the client identifier — the identifier this controller sent
    // (`image_paths` form field) comes back as `source_identifier`.
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local lookup map consumed synchronously within this function, never stored in reactive state
    const byIdentifier = new Map(
      res.results
        .filter((r) => r.source_identifier != null)
        .map((r) => [r.source_identifier, r]),
    );
    // Defensive fallback for an in-batch byte-identical duplicate: today's
    // backend can return the *second* copy of a duplicate pair with
    // `source_identifier: null` (a server-side fix is in progress), so
    // that row has no key matching any file's own identifier and used to
    // render as "failed — no result returned" even though the backend
    // actually answered for it. When a result can't be matched by
    // identifier AND the response has exactly as many rows as files sent
    // in this chunk, fall back to matching that file by request order
    // instead — never used when the lengths differ, since that's the
    // signal a result genuinely didn't come back at all.
    const canFallBackToRequestOrder = res.results.length === chunk.length;
    addSummaryTotals(res.summary);
    const again: Chunk = [];
    let engineNotReady = false;
    for (let i = 0; i < chunk.length; i++) {
      const f = chunk[i]!;
      const id = identifierFor(f);
      let r = byIdentifier.get(id);
      if (!r && canFallBackToRequestOrder) {
        const positional = res.results[i];
        if (positional && positional.source_identifier == null) r = positional;
      }
      if (r && mayResend(f.id, r)) {
        again.push(f);
        engineNotReady ||= r.error_kind === 'engine_unavailable';
        continue;
      }
      totals.uploaded_bytes += f.size;
      recordResult(f.id, id, r);
    }
    if (again.length < chunk.length) startPatienceAgain();
    if (again.length > 0) {
      queue.splice(cursor, 0, again);
      waitForServer(engineNotReady ? ENGINE_NOT_READY : SERVER_BUSY, RESEND_SECONDS);
    }
  }

  /** Whether this photo's failure passes by itself and the photo is sent again (counted here). */
  function mayResend(
    fileId: string,
    r: CurationBatchIngestResponse['results'][number],
  ): boolean {
    if (r.status !== 'failed' || !TRANSIENT_KINDS.has(r.error_kind ?? '')) return false;
    const sent = resends[fileId] ?? 0;
    if (cancelRequested || sent >= MAX_RESENDS) return false;
    resends[fileId] = sent + 1;
    return true;
  }

  function addSummaryTotals(
    summary: CurationBatchIngestResponse['summary'] | undefined,
  ): void {
    totals.detector_failures += summary?.detector_failures ?? 0;
    totals.n_embedded += summary?.n_embedded ?? 0;
    totals.n_not_embedded += summary?.n_not_embedded ?? 0;
    totals.n_embed_failed += summary?.n_embed_failed ?? 0;
    totals.n_filtered += summary?.n_filtered ?? 0;
  }

  /** Store one file's outcome and count it; `r` undefined means no result came back. */
  function recordResult(
    fileId: string,
    id: string,
    r: CurationBatchIngestResponse['results'][number] | undefined,
  ): void {
    if (!r) {
      results.set(fileId, {
        identifier: id,
        kind: 'failed',
        error: 'no result returned',
      });
      totals.failed++;
    } else if (r.status === 'success') {
      results.set(fileId, {
        identifier: id,
        kind: 'ingested',
        image_id: r.image_id,
        n_crops: r.n_crops,
        detector_errors: r.detector_errors,
        n_embedded: r.n_embedded,
        n_not_embedded: r.n_not_embedded,
        n_embed_failed: r.n_embed_failed,
      });
      totals.successful++;
      totals.crops_indexed += r.n_crops;
    } else if (r.status === 'duplicate') {
      results.set(fileId, { identifier: id, kind: 'duplicate', image_id: r.image_id });
      totals.duplicates++;
    } else {
      results.set(fileId, {
        identifier: id,
        kind: 'failed',
        error: r.error,
        error_kind: r.error_kind,
      });
      totals.failed++;
    }
  }

  function markChunk(
    chunk: Chunk,
    kind: 'failed' | 'not_sent',
    error?: string | null,
    errorKind?: string | null,
  ): void {
    for (const f of chunk) {
      const id = identifierFor(f);
      if (kind === 'failed') {
        totals.failed++;
        totals.uploaded_bytes += f.size;
      }
      results.set(f.id, {
        identifier: id,
        kind,
        error: error ?? null,
        error_kind: errorKind,
      });
    }
  }

  async function runChunk(chunk: Chunk): Promise<void> {
    const req: IngestUploadRequest = {
      files: chunk.map((f) => f.file),
      identifiers: chunk.map(identifierFor),
      source: runOpts!.source,
      ...(runOpts!.stages ? { stages: runOpts!.stages } : {}),
    };
    const bytes = bytesOf(chunk);
    let inFlightBytes = 0;
    const countSent = (n: number): void => {
      totals.uploaded_bytes += n - inFlightBytes;
      inFlightBytes = n;
    };
    try {
      const res = await deps.upload(req, abortController.signal, (fraction) =>
        countSent(Math.round(bytes * Math.min(1, fraction))),
      );
      countSent(0);
      applyResponse(chunk, res);
    } catch (e) {
      countSent(0);
      handleUploadError(chunk, e);
    }
  }

  function pauseFor(reason: string): void {
    stopWaiting();
    state = 'paused';
    pauseReason = reason;
    armPauseGate();
    toastStore.warn(`Upload paused — ${reason}`);
  }

  /** A 503: nothing of the chunk was stored, so it is sent again, by itself or on Resume. */
  function handleNotNow(chunk: Chunk, e: ApiError): void {
    queue.splice(cursor, 0, chunk);
    if (e.retryAfterSeconds === null || e instanceof MaintenanceError) {
      pauseFor(e.detail ?? 'backend unavailable');
      return;
    }
    // The other sender's refusal already decided for this chunk too.
    if (state === 'paused' || waitTimer !== null) return;
    const verdict = patience.refused(e);
    if ('wait' in verdict) waitForServer(verdict.wait, e.retryAfterSeconds);
    else pauseFor(verdict.pause);
  }

  function handleUploadError(chunk: Chunk, e: unknown): void {
    if (e instanceof ApiError && e.status === 413) {
      handleTooLarge(chunk, e);
    } else if (e instanceof ApiError && e.status === 422) {
      markChunk(chunk, 'failed', e.detail ?? 'validation failed');
    } else if (
      e instanceof ApiError &&
      e.status === 503 &&
      !proxyRefused &&
      !cancelRequested
    ) {
      handleNotNow(chunk, e);
    } else {
      // A network failure, any other refusal, or an abort: the files stay "not sent" and a
      // retry resumes through server-side content dedup (§A.4). Only the person's own
      // Cancel needs no reason.
      markChunk(chunk, 'not_sent', cancelRequested ? null : apiErrorText(e));
    }
  }

  function handleTooLarge(chunk: Chunk, e: ApiError): void {
    // The proxy's refusal is either nginx's own HTML page (an older image) or the JSON body
    // the nginx config serves with the stable `code` below; the backend's per-file 413 has none.
    const proxyRefusal =
      typeof e.body === 'string' ||
      (e.body as { code?: unknown } | null)?.code === PROXY_BODY_TOO_LARGE_CODE;
    const isBackendStyle = e.body !== null && typeof e.body === 'object' && !proxyRefusal;
    if (!isBackendStyle) {
      // The proxy's 413. Stop the whole run; do not retry.
      proxyRefused = true;
      for (const waiting of [chunk, ...queue.slice(cursor)]) {
        markChunk(waiting, 'not_sent', PROXY_REFUSED);
      }
      queue = queue.slice(0, cursor);
      stopWaiting();
      releasePause();
    } else if (!halvedOnce.has(chunk) && chunk.length > 1) {
      halvedOnce.add(chunk);
      const mid = Math.ceil(chunk.length / 2);
      const a = chunk.slice(0, mid);
      const b = chunk.slice(mid);
      halvedOnce.add(a);
      halvedOnce.add(b);
      queue.splice(cursor, 0, a, b);
    } else {
      markChunk(chunk, 'failed', e.detail ?? 'request too large', 'too_large');
    }
  }

  async function worker(): Promise<void> {
    for (;;) {
      if (cancelRequested || proxyRefused) return;
      await waitIfPaused();
      if (cancelRequested || proxyRefused) return;
      if (cursor >= queue.length) return;
      const chunk = queue[cursor]!;
      cursor++;
      inFlight++;
      await runChunk(chunk);
      inFlight--;
      deps.onChunkDone?.();
      if (cancelRequested) return;
    }
  }

  async function dispatch(): Promise<void> {
    state = 'uploading';
    const workers = Array.from({ length: concurrency }, () => worker());
    await Promise.all(workers);

    // A worker returns only once the queue is drained, on Cancel or on the proxy's refusal,
    // never while merely paused (it blocks on `waitIfPaused()` until `resume()` or `cancel()`
    // releases the gate), so there is no "still paused" branch here.
    if (cancelRequested) {
      state = 'cancelled';
      toastStore.info('Upload run canceled');
      return;
    }
    const reasons = results
      .page('not_sent', 0, results.size)
      .flatMap(([, r]) => (r.error ? [r.error] : []));
    if (reasons.length === 0) {
      state = 'done';
      toastStore.success('Upload run complete');
      return;
    }
    state = 'error';
    errorReason =
      `${plural(reasons.length, 'file')} ${reasons.length === 1 ? 'was' : 'were'} ` +
      `not sent: ${reasons.filter((r, i) => reasons.indexOf(r) === i).join('; ')}`;
    toastStore.error(errorReason);
  }

  /** What a new run and a retry both start from. */
  function arm(): void {
    stopWaiting();
    startPatienceAgain();
    resends = {};
    cancelRequested = false;
    proxyRefused = false;
    pauseReason = null;
    errorReason = null;
    abortController = new AbortController();
  }

  function announceStart(photoWords: boolean): void {
    const { queued, skipped_known, failed } = totals;
    if (queued === 0 && skipped_known > 0 && failed === 0) {
      // a re-upload of already-indexed files used to toast
      // "Upload started (0 images queued)" and then show nothing.
      const where = photoWords
        ? 'already in your library (see the Already there tab)'
        : 'already indexed (see the Skipped tab)';
      toastStore.info(`Nothing to upload: ${skipped_known} ${where}`);
    } else {
      const what = photoWords
        ? plural(queued, 'photo')
        : `${plural(queued, 'image')} queued`;
      toastStore.info(`Upload started (${what})`);
    }
  }

  return {
    get state() {
      return state;
    },
    get totals() {
      return totals;
    },
    get results() {
      return results;
    },
    get pauseReason() {
      return pauseReason;
    },
    get waitReason() {
      return waitReason;
    },
    get errorReason() {
      return errorReason;
    },

    async start(files, opts) {
      runOpts = opts;
      arm();
      Object.assign(totals, emptyTotals());
      results.clear();
      // eslint-disable-next-line svelte/prefer-svelte-reactivity -- see filesById declaration above
      filesById = new Map(files.map((f) => [f.id, f]));

      state = 'prefiltering';
      const remaining = await runPrefilter(files);
      if (cancelRequested) {
        state = 'cancelled';
        return;
      }
      enqueue(remaining);
      announceStart(opts.photoWords ?? false);
      await dispatch();
    },

    pause() {
      if (state !== 'uploading' && state !== 'waiting') return;
      stopWaiting();
      state = 'paused';
      armPauseGate();
    },

    resume() {
      if (state !== 'paused') return;
      pauseReason = null;
      startPatienceAgain();
      state = 'uploading';
      // The workers spawned by the original dispatch() are still alive,
      // blocked inside `waitIfPaused()` — releasing the gate wakes them
      // in place. No re-dispatch needed (see dispatch()'s own comment).
      releasePause();
    },

    cancel() {
      cancelRequested = true;
      abortController.abort();
      stopWaiting();
      releasePause();
      for (let i = cursor; i < queue.length; i++) {
        markChunk(queue[i]!, 'not_sent');
      }
      queue = queue.slice(0, cursor);
      if (inFlight === 0) state = 'cancelled';
    },

    async retryFailed() {
      const retryable = results.retryable();
      if (retryable.length === 0) return;
      const files: IngestFile[] = [];
      for (const [id] of retryable) {
        const f = filesById.get(id);
        if (f) files.push(f);
      }
      for (const [id, r] of retryable) {
        if (r.kind === 'failed') totals.failed--;
        // Take back what `enqueue` adds again; an oversize file was never queued.
        const size = filesById.get(id)?.size;
        if (size !== undefined && size <= deps.config.uploadMaxBytes) {
          totals.queued--;
          totals.queued_bytes -= size;
          if (r.kind === 'failed') totals.uploaded_bytes -= size;
        }
        results.delete(id);
      }
      arm();
      enqueue(files);
      await dispatch();
    },
  };
}
