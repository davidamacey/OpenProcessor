/**
 * One bulk-ingest panel's state. The served run is the only source: the
 * controller re-reads it after the served `poll_after_s` (null = over, polling
 * stops) and renders status, counts, rates and timings as served. Nothing is
 * computed or decided here; whether a source is acceptable, whether a run is
 * already live and what a start resumes are the backend's answers.
 */
import { apiErrorText } from '$lib/api_errors';
import { skipsOf, type StageName } from '$lib/processing/skipStages';
import {
  cancelBulkIngest,
  getBulkIngest,
  getBulkIngestConfig,
  getBulkIngestFailures,
  listBulkIngests,
  previewBulkIngest,
  startBulkIngest,
} from '$lib/api_bulkIngest';
import type {
  BulkIngestConfig,
  BulkIngestFailurePage,
  BulkIngestRequest,
  BulkIngestRun,
  BulkPreview,
  BulkPreviewRequest,
  BulkSourceKind,
} from '$lib/types_bulkIngest';

const FAILURES_PAGE_SIZE = 20;
const RECENT_RUNS = 5;

export interface BulkDeps {
  getBulkIngestConfig: typeof getBulkIngestConfig;
  startBulkIngest: typeof startBulkIngest;
  listBulkIngests: typeof listBulkIngests;
  getBulkIngest: typeof getBulkIngest;
  getBulkIngestFailures: typeof getBulkIngestFailures;
  cancelBulkIngest: typeof cancelBulkIngest;
  previewBulkIngest: typeof previewBulkIngest;
}

const DEFAULT_DEPS: BulkDeps = {
  getBulkIngestConfig,
  startBulkIngest,
  listBulkIngests,
  getBulkIngest,
  getBulkIngestFailures,
  cancelBulkIngest,
  previewBulkIngest,
};

export interface BulkForm {
  kind: BulkSourceKind;
  path: string;
  source: string;
  extensions: string;
  batchSize: number | null;
  concurrency: number | null;
  /** The stages to leave out of this run (the request's `stages` override). */
  skipped: StageName[];
}

export class BulkIngest {
  config = $state<BulkIngestConfig | null>(null);
  configError = $state<string | null>(null);
  run = $state<BulkIngestRun | null>(null);
  recent = $state<BulkIngestRun[]>([]);
  failures = $state<BulkIngestFailurePage | null>(null);
  /** The cursor that read each failures page shown so far (`null` is the first page); the last is the
   *  page on screen, so Previous steps back without the server paging backwards. */
  failuresCursors = $state<(string | null)[]>([null]);
  actionError = $state<string | null>(null);
  loadError = $state<string | null>(null);
  busy = $state(false);
  preview = $state<BulkPreview | null>(null);
  previewing = $state(false);
  previewError = $state<string | null>(null);

  form = $state<BulkForm>({
    kind: 'folder',
    path: '',
    source: 'bulk_ingest',
    extensions: '',
    batchSize: null,
    concurrency: null,
    skipped: [],
  });

  #deps: BulkDeps;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #stopped = false;
  #previewAbort: AbortController | null = null;

  constructor(deps: Partial<BulkDeps> = {}) {
    this.#deps = { ...DEFAULT_DEPS, ...deps };
  }

  get live(): boolean {
    return this.run?.poll_after_s != null;
  }

  /** The source and extensions exactly as the form states them (a preview sends
   *  only these). */
  get previewRequest(): BulkPreviewRequest {
    const f = this.form;
    const body: BulkPreviewRequest = {
      [f.kind === 'folder' ? 'folder' : 'manifest']: f.path.trim(),
    };
    const extensions = f.extensions
      .split(',')
      .map((e) => e.trim())
      .filter((e) => e.length > 0);
    if (extensions.length > 0) body.extensions = extensions;
    return body;
  }

  /** The request exactly as the form states it; unset options stay unset so the
   *  backend's served defaults apply. */
  get request(): BulkIngestRequest {
    const f = this.form;
    const body: BulkIngestRequest = {
      ...this.previewRequest,
      source: f.source.trim() || 'bulk_ingest',
    };
    if (f.batchSize) body.batch_size = f.batchSize;
    if (f.concurrency) body.concurrency = f.concurrency;
    const stages = skipsOf(f.skipped);
    if (stages) body.stages = stages;
    return body;
  }

  get canPreview(): boolean {
    return !this.previewing && this.form.path.trim().length > 0;
  }

  get canStart(): boolean {
    return !this.busy && !this.live && this.form.path.trim().length > 0;
  }

  async init(): Promise<void> {
    this.#stopped = false;
    try {
      this.config = await this.#deps.getBulkIngestConfig();
      this.configError = null;
    } catch (e) {
      this.configError = apiErrorText(e);
      return;
    }
    await this.refreshRecent();
    // Pick up a run started from another tab or the command line.
    const newest = this.recent[0];
    if (newest && !this.run) this.#adopt(newest);
  }

  stop(): void {
    this.#stopped = true;
    this.#clearTimer();
    this.#previewAbort?.abort();
  }

  async refreshRecent(): Promise<void> {
    try {
      this.recent = (await this.#deps.listBulkIngests({ page_size: RECENT_RUNS })).items;
      this.loadError = null;
    } catch (e) {
      this.loadError = apiErrorText(e);
    }
  }

  #clearTimer(): void {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
  }

  #adopt(run: BulkIngestRun): void {
    this.run = run;
    this.#clearTimer();
    if (run.poll_after_s == null) {
      void this.#finished(run);
      return;
    }
    if (this.#stopped) return;
    this.#timer = setTimeout(
      () => void this.poll(),
      Math.max(0, run.poll_after_s) * 1000,
    );
  }

  /** Show an earlier run (and follow it when it is live). */
  select(run: BulkIngestRun): void {
    this.failures = null;
    this.#adopt(run);
  }

  async #finished(run: BulkIngestRun): Promise<void> {
    await this.refreshRecent();
    if (run.progress.failed > 0) await this.loadFailures();
    else this.failures = null;
  }

  async poll(): Promise<void> {
    const current = this.run;
    if (!current) return;
    try {
      const next = await this.#deps.getBulkIngest(current.run_id);
      this.loadError = null;
      this.#adopt(next);
    } catch (e) {
      this.loadError = apiErrorText(e);
      // A transient failure keeps following a live run.
      if (!this.#stopped && current.poll_after_s != null) {
        this.#clearTimer();
        this.#timer = setTimeout(() => void this.poll(), current.poll_after_s * 1000);
      }
    }
  }

  /** Ask the backend what the source holds and costs; nothing is ingested. A second
   *  press while one is running cancels it (the aborted request stops the walk). */
  async runPreview(): Promise<boolean> {
    if (this.previewing) {
      this.#previewAbort?.abort();
      return false;
    }
    const abort = new AbortController();
    this.#previewAbort = abort;
    this.previewing = true;
    this.previewError = null;
    this.preview = null;
    try {
      this.preview = await this.#deps.previewBulkIngest(
        this.previewRequest,
        abort.signal,
      );
      return true;
    } catch (e) {
      if (!abort.signal.aborted) this.previewError = apiErrorText(e);
      return false;
    } finally {
      this.previewing = false;
      this.#previewAbort = null;
    }
  }

  async start(request: BulkIngestRequest = this.request): Promise<boolean> {
    if (this.busy) return false;
    this.busy = true;
    this.actionError = null;
    this.failures = null;
    this.preview = null;
    try {
      this.#adopt(await this.#deps.startBulkIngest(request));
      return true;
    } catch (e) {
      this.actionError = apiErrorText(e);
      return false;
    } finally {
      this.busy = false;
    }
  }

  /** Start the same source again: the backend continues the run it left off. */
  resume(run: BulkIngestRun): Promise<boolean> {
    // A registered source runs with its own options; a path source repeats the run's.
    const body: BulkIngestRequest =
      run.source.kind === 'queue'
        ? { source_id: run.source.path }
        : {
            [run.source.kind === 'folder' ? 'folder' : 'manifest']: run.source.path,
            source: run.options.source_tag,
            extensions: run.source.extensions,
            batch_size: run.options.batch_size,
            concurrency: run.options.concurrency,
          };
    return this.start(body);
  }

  async cancel(): Promise<boolean> {
    const current = this.run;
    if (!current || this.busy) return false;
    this.busy = true;
    this.actionError = null;
    try {
      this.#adopt(await this.#deps.cancelBulkIngest(current.run_id));
      return true;
    } catch (e) {
      this.actionError = apiErrorText(e);
      return false;
    } finally {
      this.busy = false;
    }
  }

  get hasPreviousFailures(): boolean {
    return this.failuresCursors.length > 1;
  }

  get hasNextFailures(): boolean {
    return this.failures?.next_cursor != null;
  }

  /** The first page of the run's failures. */
  async loadFailures(): Promise<void> {
    await this.#readFailures([null]);
  }

  async nextFailures(): Promise<void> {
    const next = this.failures?.next_cursor;
    if (next == null) return;
    await this.#readFailures([...this.failuresCursors, next]);
  }

  async previousFailures(): Promise<void> {
    if (!this.hasPreviousFailures) return;
    await this.#readFailures(this.failuresCursors.slice(0, -1));
  }

  async #readFailures(cursors: (string | null)[]): Promise<void> {
    const current = this.run;
    if (!current) return;
    try {
      this.failures = await this.#deps.getBulkIngestFailures(current.run_id, {
        cursor: cursors[cursors.length - 1],
        limit: FAILURES_PAGE_SIZE,
      });
      this.failuresCursors = cursors;
    } catch (e) {
      this.loadError = apiErrorText(e);
    }
  }
}
