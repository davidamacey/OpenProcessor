/**
 * Clears a `near_dup_stale` refusal: runs the stale levels one after the other, the image level
 * first. The server refuses an item run before the first image run is done and starts one itself
 * after an image run, so that job is followed instead of asking for a second. The refused action (freeze, export) is retried
 * by the user afterwards; this controller never retries it.
 */
import { apiErrorText } from '$lib/api_errors';
import { startNearDupRun } from '$lib/api_nearDup';
import { followJob } from '$lib/jobs/followJob';
import { runModeFor } from '$lib/nearDup/staleRefusal';
import type { JobView } from '$lib/types_jobs';
import type { NearDupStaleLevel } from '$lib/nearDup/wireTypes';

/** `onCurrent` runs once every stale level has been brought up to date. */
export function createNearDupRefreshController(onCurrent?: () => void) {
  let stale = $state<NearDupStaleLevel[]>([]);
  let busy = $state<boolean>(false);
  let message = $state<string | null>(null);
  let error = $state<string | null>(null);
  let controller: AbortController | null = null;

  function show(levels: NearDupStaleLevel[]): void {
    stale = levels;
    message = null;
    error = null;
  }

  function clear(): void {
    stale = [];
    message = null;
    error = null;
  }

  async function refresh(): Promise<void> {
    if (busy || stale.length === 0) return;
    busy = true;
    error = null;
    const mine = new AbortController();
    controller = mine;
    try {
      const levels = [...stale].sort(
        (a, b) => Number(a.level === 'item') - Number(b.level === 'item'),
      );
      let chained: string | null = null;
      for (const lv of levels) {
        const id =
          (lv.level === 'item' && chained) ||
          (await startNearDupRun({ level: lv.level, mode: runModeFor(lv) }, mine.signal))
            .job_id;
        const done: JobView = await followJob(id, {
          signal: mine.signal,
          onUpdate: (job) => {
            message = `${lv.level} level: ${job.status}`;
          },
        });
        if (done.status !== 'completed') {
          error = `${lv.level} level run ${done.status}${done.error_message ? `: ${done.error_message}` : ''}`;
          return;
        }
        const next = done.result?.item_job_id;
        chained = typeof next === 'string' ? next : null;
      }
      stale = [];
      message = 'Near-duplicate groups are up to date. Run the action again.';
      onCurrent?.();
    } catch (e) {
      if (!mine.signal.aborted) error = apiErrorText(e);
    } finally {
      busy = false;
      if (controller === mine) controller = null;
    }
  }

  function dispose(): void {
    controller?.abort();
  }

  return {
    get stale() {
      return stale;
    },
    get busy() {
      return busy;
    },
    get message() {
      return message;
    },
    get error() {
      return error;
    },
    show,
    clear,
    refresh,
    dispose,
  };
}

export type NearDupRefreshController = ReturnType<typeof createNearDupRefreshController>;
