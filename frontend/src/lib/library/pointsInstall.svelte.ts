/**
 * The state behind the "Places of interest" section of the library settings: the served status of
 * the data set, the install start and the refresh a poll calls while an install runs. It decides
 * nothing about words: the sentences, the state and phase labels and the sizes are the server's;
 * this only says whether an install is under way, so the act is offered once and the status is
 * read again while it runs.
 */
import type { PointsStatus } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { getPoints, installPoints } from '$lib/api_libraryPoints';

/** How often the status is read while an install runs. */
export const POINTS_POLL_MS = 3000;

/** The job states that still progress or hold the one install slot (`STATE_LABELS` of
 *  `src/domain/points_of_interest.py`): the rest are ends. */
const RUNNING_STATES: ReadonlySet<string> = new Set([
  'queued',
  'running',
  'paused',
  'cancelling',
]);

export class PointsController {
  points = $state.raw<PointsStatus | null>(null);
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  starting = $state(false);
  /** The served sentence of a refused start. */
  notice = $state<string | null>(null);

  running = $derived(
    this.points?.install ? RUNNING_STATES.has(this.points.install.state) : false,
  );
  canInstall = $derived(this.points !== null && !this.running && !this.starting);

  /** The first read; a failure is shown with a retry. */
  async load(signal?: AbortSignal): Promise<void> {
    this.status = 'loading';
    try {
      this.points = await getPoints(signal);
      this.status = 'ready';
    } catch {
      if (!signal?.aborted) this.status = 'failed';
    }
  }

  /** A poll read: a failed read keeps the last status on screen and the poll goes on. */
  async refresh(signal?: AbortSignal): Promise<void> {
    try {
      const next = await getPoints(signal);
      if (!signal?.aborted) this.points = next;
    } catch {
      /* the next tick reads again */
    }
  }

  /** Downloads and loads the whole world's places: the one install, deployment-wide. */
  async start(): Promise<void> {
    if (this.starting || this.running) return;
    this.starting = true;
    this.notice = null;
    try {
      this.points = await installPoints({ countries: null });
    } catch (e) {
      this.notice = apiErrorText(e);
    } finally {
      this.starting = false;
    }
  }
}
