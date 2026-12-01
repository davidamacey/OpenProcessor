/**
 * The server's maintenance state (a restore swapping databases): the last served
 * `MaintenanceState`, taken from a refused request (`apiFetch` hands over the 503's state), from
 * the backup overview, or from a read of `GET /maintenance`.
 *
 * While the state is not `off` this store reads it every 2 s, one read at a time (10 s once 5
 * reads in a row failed, as while the server restarts), and when the server says `off` it stops
 * and reloads the page the person was on, so no screen keeps what it showed before the restore.
 *
 * After a restore is started, `expectRestore` also watches that job until the server has entered
 * maintenance: a restore that failed before it began is said so with the served sentence, and a
 * restore that was over between two reads reloads the page. Nothing here decides a level or a
 * sentence; it holds what the server served.
 */
import type { MaintenanceState } from '$contracts/ts/libraryWire';
import { setMaintenanceListener } from '$lib/api';
import { getMaintenance } from '$lib/api_backup';
import { getDeploymentJob } from '$lib/api_jobs';
import { JOB_ACTIVE_STATUSES, JOB_DONE_STATUSES, type JobView } from '$lib/types_jobs';
import { toastStore } from '$stores/toast.svelte';

const POLL_MS = 2000;
const SLOW_POLL_MS = 10_000;
const SLOW_AFTER_FAILURES = 5;
const NO_REASON = 'The restore did not start.';

export interface MaintenanceDeps {
  read: (signal?: AbortSignal) => Promise<MaintenanceState>;
  readJob: (jobId: string, signal?: AbortSignal) => Promise<JobView>;
  reload: () => void;
  onRestoreFailed: (message: string) => void;
}

const OFF: MaintenanceState = {
  level: 'off',
  reason: null,
  run_id: null,
  step: 0,
  steps_total: 0,
  label: '',
  message: '',
  since: null,
};

export class MaintenanceStore {
  state = $state<MaintenanceState>(OFF);
  #deps: MaintenanceDeps;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #inFlight = false;
  #failures = 0;
  #restoreJob: string | null = null;

  constructor(deps: MaintenanceDeps) {
    this.#deps = deps;
  }

  /** The server refuses every request while it is offline. */
  get offline(): boolean {
    return this.state.level === 'offline';
  }

  /** The server answers reads only. */
  get readOnly(): boolean {
    return this.state.level === 'read_only';
  }

  /** Takes a served state and, while it is not `off`, starts reading it. */
  accept(next: MaintenanceState): void {
    this.state = next;
    if (next.level !== 'off') this.#restoreJob = null;
    if (this.#wanted()) this.#ensureScheduled();
    else this.#clearTimer();
  }

  /** A restore job was started: watch the server until it has entered maintenance. */
  expectRestore(jobId: string): void {
    this.#restoreJob = jobId;
    this.#ensureScheduled();
  }

  /** Stops reading and forgets the state (tests). */
  reset(): void {
    this.#clearTimer();
    this.state = OFF;
    this.#failures = 0;
    this.#restoreJob = null;
  }

  #wanted(): boolean {
    return this.state.level !== 'off' || this.#restoreJob !== null;
  }

  #clearTimer(): void {
    if (this.#timer !== null) clearTimeout(this.#timer);
    this.#timer = null;
  }

  #ensureScheduled(): void {
    if (this.#timer !== null || this.#inFlight) return;
    this.#schedule();
  }

  #schedule(): void {
    if (!this.#wanted()) return;
    const delay = this.#failures >= SLOW_AFTER_FAILURES ? SLOW_POLL_MS : POLL_MS;
    this.#timer = setTimeout(() => void this.#tick(), delay);
  }

  async #tick(): Promise<void> {
    this.#timer = null;
    this.#inFlight = true;
    try {
      const next = await this.#deps.read();
      this.#failures = 0;
      this.state = next;
      await this.#afterRead(next);
    } catch {
      this.#failures += 1;
    } finally {
      this.#inFlight = false;
    }
    this.#schedule();
  }

  async #afterRead(next: MaintenanceState): Promise<void> {
    if (next.level !== 'off') {
      this.#restoreJob = null;
      return;
    }
    const jobId = this.#restoreJob;
    if (jobId === null) {
      this.#deps.reload();
      return;
    }
    const job = await this.#deps.readJob(jobId);
    if (JOB_ACTIVE_STATUSES.includes(job.status)) return;
    this.#restoreJob = null;
    if (JOB_DONE_STATUSES.includes(job.status)) this.#deps.reload();
    else this.#deps.onRestoreFailed(job.error_message ?? NO_REASON);
  }
}

export function createMaintenanceStore(deps: MaintenanceDeps): MaintenanceStore {
  return new MaintenanceStore(deps);
}

export const maintenance = createMaintenanceStore({
  read: getMaintenance,
  readJob: getDeploymentJob,
  reload: () => window.location.reload(),
  onRestoreFailed: (message) => void toastStore.error(message),
});
setMaintenanceListener((next) => maintenance.accept(next));
