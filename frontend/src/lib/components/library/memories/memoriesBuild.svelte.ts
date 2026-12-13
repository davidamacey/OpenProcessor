/**
 * "Build memories now": queues the memories build (`POST {L}/memories/build`) and follows its job
 * to the end with the same job read the app uses for every other job. The job's label, its
 * progress, its result and, when it made nothing new, its `sentence` are the server's; this adds
 * nothing up and decides no reason. A refusal
 * (memories switched off, a build already running) is shown as the server worded it.
 */
import type { JobRefWire } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { buildMemories } from '$lib/api_libraryMemories';
import { followJob, type FollowJobOptions } from '$lib/jobs/followJob';
import { plural } from '$lib/format/plural';
import type { JobView } from '$lib/types_jobs';

export type BuildPhase = 'idle' | 'running' | 'done' | 'failed';

interface Deps {
  start?: () => Promise<JobRefWire>;
  follow?: (jobId: string, opts: FollowJobOptions) => Promise<JobView>;
}

const num = (v: unknown): number | null => (typeof v === 'number' ? v : null);

/** The served sentence of a build that made nothing new; else the counts of what it made. */
function outcomeWords(result: JobView['result']): string {
  const sentence = result?.sentence;
  if (result?.outcome !== 'made' && typeof sentence === 'string' && sentence)
    return sentence;
  const made = num(result?.created) ?? 0;
  const updated = num(result?.rebuilt) ?? 0;
  if (made === 0 && updated === 0) return 'No new memories were made';
  const rebuilt = updated > 0 ? `, updated ${updated.toLocaleString()}` : '';
  return `Made ${plural(made, 'memory', 'memories')}${rebuilt}`;
}

export class MemoriesBuild {
  phase = $state<BuildPhase>('idle');
  /** The job's served label ("Make memories"). */
  label = $state('');
  /** "2 of 5" while the job reports it; null otherwise. */
  progress = $state<string | null>(null);
  /** The job is queued, waiting for a worker. */
  queued = $state(false);
  outcome = $state('');
  failure = $state('');
  /** Runs once a build finished, so the lists on the page read again. */
  onmade: (() => void) | null = null;

  readonly #start: () => Promise<JobRefWire>;
  readonly #follow: (jobId: string, opts: FollowJobOptions) => Promise<JobView>;

  constructor(deps: Deps = {}) {
    this.#start = deps.start ?? (() => buildMemories(null));
    this.#follow = deps.follow ?? followJob;
  }

  async run(): Promise<void> {
    if (this.phase === 'running') return;
    this.phase = 'running';
    this.progress = null;
    this.queued = true;
    this.outcome = this.failure = '';
    try {
      const ref = await this.#start();
      this.label = ref.label;
      const done = await this.#follow(ref.id, { onUpdate: (j) => this.#seen(j) });
      this.#finish(done);
    } catch (e) {
      this.failure = apiErrorText(e);
      this.phase = 'failed';
    } finally {
      this.progress = null;
      this.queued = false;
    }
  }

  #seen(job: JobView): void {
    this.queued = job.status === 'queued';
    const done = num(job.progress.done);
    const total = num(job.progress.total);
    this.progress = done !== null && total !== null ? `${done} of ${total}` : null;
  }

  #finish(job: JobView): void {
    if (job.status !== 'completed' && job.status !== 'completed_with_errors') {
      this.failure =
        job.error_message ?? job.pause_reason ?? 'The memories were not built';
      this.phase = 'failed';
      return;
    }
    this.outcome = outcomeWords(job.result);
    this.phase = 'done';
    this.onmade?.();
  }
}
