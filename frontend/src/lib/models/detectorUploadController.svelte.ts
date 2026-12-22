/**
 * The Add a detector form's state: the chosen file, name and purpose, the upload, and the bounded follow of
 * the export job until it ends. Every word shown (stage message, refusal, load message) is the
 * server's; `error_code` is kept for the screen's layout only.
 */
import { getExportTask, uploadDetector } from '$lib/api_models';
import { apiErrorText } from '$lib/api_errors';
import type { ExportTaskResponse, ExportTaskStatus } from '$lib/types_models';

export type UploadPhase = 'idle' | 'sending' | 'following' | 'done' | 'failed';

const POLL_MS = 1500;
/** About ten minutes of following; an export that runs longer is reported, never followed on. */
const MAX_POLLS = 400;
const MAX_READ_FAILURES = 3;
const ENDED = new Set(['completed', 'failed', 'cancelled']);

export interface UploadDeps {
  upload?: (file: File, name: string, purpose: string) => Promise<ExportTaskResponse>;
  getTask?: (id: string) => Promise<ExportTaskStatus>;
  wait?: (ms: number) => Promise<void>;
  /** Called once a job has ended, so the model list can be read again. */
  onfinished?: () => void;
}

export class DetectorUploadController {
  file = $state.raw<File | null>(null);
  name = $state('');
  purpose = $state('');
  phase = $state<UploadPhase>('idle');
  task = $state.raw<ExportTaskStatus | null>(null);
  error = $state<string | null>(null);
  #deps: UploadDeps;
  #abort = new AbortController();

  constructor(deps: UploadDeps = {}) {
    this.#deps = deps;
  }

  get busy(): boolean {
    return this.phase === 'sending' || this.phase === 'following';
  }

  /** A file and a purpose are required; the name may be left to the server. */
  get ready(): boolean {
    return this.file !== null && this.purpose.trim() !== '';
  }

  async submit(): Promise<void> {
    if (!this.file || !this.ready || this.busy) return;
    this.error = null;
    this.task = null;
    this.phase = 'sending';
    let accepted: ExportTaskResponse;
    try {
      accepted = await (
        this.#deps.upload ?? ((f, n, p) => uploadDetector(f, n, p, this.#abort.signal))
      )(this.file, this.name, this.purpose);
    } catch (e) {
      this.error = apiErrorText(e);
      this.phase = 'failed';
      return;
    }
    this.phase = 'following';
    await this.#follow(accepted.task_id);
  }

  async #follow(id: string): Promise<void> {
    const read =
      this.#deps.getTask ?? ((t: string) => getExportTask(t, this.#abort.signal));
    const wait =
      this.#deps.wait ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
    let failures = 0;
    for (let n = 0; n < MAX_POLLS; n++) {
      if (this.#abort.signal.aborted) return;
      try {
        const status = await read(id);
        failures = 0;
        this.task = status;
        if (ENDED.has(status.status)) {
          this.phase = status.status === 'completed' ? 'done' : 'failed';
          this.#deps.onfinished?.();
          return;
        }
      } catch (e) {
        if (++failures >= MAX_READ_FAILURES) {
          this.error = apiErrorText(e);
          this.phase = 'failed';
          return;
        }
      }
      await wait(POLL_MS);
    }
    this.error = 'The export is still running. Check the model list again later.';
    this.phase = 'failed';
  }

  dispose(): void {
    this.#abort.abort();
  }
}
