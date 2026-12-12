/**
 * Runs one video backfill step the server offered after a save that turned a video task on: the
 * step's own request is posted to the analyse route as served and the job it starts is followed.
 * Nothing is confirmed here: the server never confirms losses for a backfill, it leaves those
 * videos alone and says so (`skipped`). What the job is doing is the job's own served status.
 */
import type { VideoBackfillStep } from '$contracts/ts/curationWire';
import type {
  VideoAnalyseSkipped,
  VideoAnalyseStarted,
  VideoReanalysisLoss,
} from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { analyseVideos } from '$lib/api_libraryVideo';
import { followJob } from '$lib/jobs/followJob';
import type { JobView } from '$lib/types_jobs';

/** What came of one pass: the job's end, the videos the server left alone and whether more remain. */
export interface PassOutcome {
  status: string | null;
  error: string | null;
  skipped: VideoReanalysisLoss[];
  moreRemain: boolean;
}

export type VideoStepState =
  | { phase: 'starting' }
  | { phase: 'running'; status: string }
  | ({ phase: 'finished' } & PassOutcome)
  | { phase: 'failed'; error: string };

export interface VideoBackfillDeps {
  analyse: (
    body: Parameters<typeof analyseVideos>[0],
    signal?: AbortSignal,
  ) => Promise<VideoAnalyseStarted | VideoAnalyseSkipped>;
  follow: typeof followJob;
}

const DEFAULT_DEPS: VideoBackfillDeps = { analyse: analyseVideos, follow: followJob };

export class VideoBackfillRunner {
  /** Per stage: what its pass is doing; absent until the button is pressed. */
  states = $state<Record<string, VideoStepState>>({});

  #deps: VideoBackfillDeps;
  #abort = new AbortController();

  constructor(deps: VideoBackfillDeps = DEFAULT_DEPS) {
    this.#deps = deps;
  }

  busy(stage: string): boolean {
    const s = this.states[stage];
    return s?.phase === 'starting' || s?.phase === 'running';
  }

  async run(step: VideoBackfillStep): Promise<void> {
    if (this.busy(step.stage)) return;
    this.states[step.stage] = { phase: 'starting' };
    const signal = this.#abort.signal;
    try {
      const answer = await this.#deps.analyse(
        {
          selection: null,
          missing_stage: step.request.missing_stage,
          choice: null,
          confirm_losses: false,
        },
        signal,
      );
      const rest = { skipped: answer.skipped, moreRemain: answer.more_remain };
      if (!('id' in answer)) {
        this.states[step.stage] = {
          phase: 'finished',
          status: null,
          error: null,
          ...rest,
        };
        return;
      }
      const done = await this.#deps.follow(answer.id, {
        signal,
        onUpdate: (job: JobView) => {
          this.states[step.stage] = { phase: 'running', status: job.status };
        },
      });
      this.states[step.stage] = {
        phase: 'finished',
        status: done.status,
        error: done.error_message,
        ...rest,
      };
    } catch (e) {
      if (signal.aborted) return;
      this.states[step.stage] = { phase: 'failed', error: apiErrorText(e) };
    }
  }

  dispose(): void {
    this.#abort.abort();
  }
}
