/**
 * Runs one backfill step the server offered after a save that turned a stage on. The step
 * names what to do: a `suggested_reprocess` is posted to the reprocess route as served, an
 * `action` starts the near-duplicate or the cluster run the rest of the app already starts.
 * What the job is doing is the job's own served status; nothing is guessed here.
 */
import type { BackfillStep, ProcessingView } from '$contracts/ts/curationWire';
import { startClusterRun } from '$lib/api_clusters';
import { apiErrorText } from '$lib/api_errors';
import { startNearDupRun } from '$lib/api_nearDup';
import { reprocessBatch } from '$lib/api_reprocess';
import { followJob } from '$lib/jobs/followJob';
import type { JobView } from '$lib/types_jobs';

export type StepState =
  | { phase: 'starting' }
  | { phase: 'running'; status: string }
  | { phase: 'finished'; status: string; error: string | null }
  | { phase: 'failed'; error: string };

export interface BackfillDeps {
  reprocess: typeof reprocessBatch;
  nearDup: typeof startNearDupRun;
  cluster: typeof startClusterRun;
  follow: typeof followJob;
}

const DEFAULT_DEPS: BackfillDeps = {
  reprocess: reprocessBatch,
  nearDup: startNearDupRun,
  cluster: startClusterRun,
  follow: followJob,
};

export class BackfillRunner {
  /** Per stage: what its job is doing; absent until the button is pressed. */
  states = $state<Record<string, StepState>>({});

  #deps: BackfillDeps;
  #abort = new AbortController();

  constructor(deps: BackfillDeps = DEFAULT_DEPS) {
    this.#deps = deps;
  }

  busy(stage: string): boolean {
    const s = this.states[stage];
    return s?.phase === 'starting' || s?.phase === 'running';
  }

  async run(step: BackfillStep, kind: ProcessingView['kind']): Promise<void> {
    if (this.busy(step.stage)) return;
    this.states[step.stage] = { phase: 'starting' };
    const signal = this.#abort.signal;
    try {
      const jobId = await this.#start(step, kind, signal);
      if (jobId === null) {
        this.states[step.stage] = { phase: 'finished', status: 'completed', error: null };
        return;
      }
      const done = await this.#deps.follow(jobId, {
        signal,
        onUpdate: (job: JobView) => {
          this.states[step.stage] = { phase: 'running', status: job.status };
        },
      });
      this.states[step.stage] = {
        phase: 'finished',
        status: done.status,
        error: done.error_message,
      };
    } catch (e) {
      if (signal.aborted) return;
      this.states[step.stage] = { phase: 'failed', error: apiErrorText(e) };
    }
  }

  /** The id of the job the step started, or null when the answer carries none. */
  async #start(
    step: BackfillStep,
    kind: ProcessingView['kind'],
    signal: AbortSignal,
  ): Promise<string | null> {
    if (step.suggested_reprocess) {
      const answer = await this.#deps.reprocess(
        step.suggested_reprocess as Parameters<BackfillDeps['reprocess']>[0],
        signal,
      );
      return answer.job?.job_id ?? null;
    }
    if (step.action === 'near_duplicates_run') {
      const level = kind === 'library' ? 'image' : 'item';
      return (await this.#deps.nearDup({ level, mode: 'full' }, signal)).job_id;
    }
    if (step.action === 'cluster_run') {
      return (await this.#deps.cluster('region_box', signal)).job_id;
    }
    throw new Error('The server offered a step with nothing to run.');
  }

  dispose(): void {
    this.#abort.abort();
  }
}
