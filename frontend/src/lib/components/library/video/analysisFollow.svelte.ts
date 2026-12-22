/**
 * Keeps one video's page current while the video is analyzed: reads the video again while the
 * server says it is waiting or being analyzed, and while the job of an "Analyze again with" run is
 * active (a video analyzed before reads as done until that run stores its first part). `ends`
 * counts the runs that have ended on the video, so the screen reads again what the run made.
 * Call it while a component is set up: it reads until the component goes.
 */
import type {
  VideoAnalyseSkipped,
  VideoAnalyseStarted,
  VideoAnalysis,
  VideoDetail,
} from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { getJob } from '$lib/api_jobs';
import { getVideo } from '$lib/api_libraryVideo';
import { pollWhile } from '$lib/jobs/followJob';
import { JOB_ACTIVE_STATUSES, JOB_DONE_STATUSES, type JobView } from '$lib/types_jobs';

const FIRST_READ_MS = 2000;
const SLOWEST_READ_MS = 5000;

const JOB_WORDS: Partial<Record<JobView['status'], string>> = {
  queued: 'waiting to start',
  running: 'running',
  cancelling: 'stopping',
};

const analysing = (a: VideoAnalysis | null | undefined): boolean =>
  a?.state === 'waiting' || a?.state === 'analysing';

export interface AnalysisFollowOptions {
  imageId: () => string;
  /** Where the analysis of the video on screen stands. */
  analysis: () => VideoAnalysis | null | undefined;
  /** A newer read of the video. */
  onvideo: (video: VideoDetail) => void;
  /** A run has ended. */
  onend?: () => void;
}

interface Run {
  imageId: string;
  jobId: string;
  label: string;
}

export function createAnalysisFollow(options: AnalysisFollowOptions) {
  let run = $state.raw<Run | null>(null);
  let status = $state<JobView['status'] | null>(null);
  let ended = $state.raw({ imageId: '', count: 0 });
  let failure = $state.raw<{ imageId: string; words: string; unread: boolean } | null>(
    null,
  );
  let attempt = $state(0);

  const mine = $derived(run?.imageId === options.imageId() ? run : null);
  const active = $derived(mine !== null || analysing(options.analysis()));

  $effect(() => {
    if (!active) return;
    const imageId = options.imageId();
    const followed = mine;
    void attempt;
    const ctrl = new AbortController();
    void pollWhile(
      async (signal) => {
        // The job first: once it has ended, the video read after it holds what it made.
        const job = followed ? await getJob(followed.jobId, signal) : null;
        return { job, video: await getVideo(imageId, signal) };
      },
      ({ job, video }) =>
        job ? JOB_ACTIVE_STATUSES.includes(job.status) : analysing(video.analysis),
      {
        signal: ctrl.signal,
        intervalMs: FIRST_READ_MS,
        maxIntervalMs: SLOWEST_READ_MS,
        onUpdate: ({ job, video }) => {
          if (ctrl.signal.aborted) return;
          options.onvideo(video);
          status = job?.status ?? null;
          if (job ? JOB_ACTIVE_STATUSES.includes(job.status) : analysing(video.analysis))
            return;
          if (job && !JOB_DONE_STATUSES.includes(job.status))
            failure = {
              imageId,
              words:
                job.error_message ?? job.pause_reason ?? 'The analysis did not finish.',
              unread: false,
            };
          run = null;
          ended = {
            imageId,
            count: (ended.imageId === imageId ? ended.count : 0) + 1,
          };
          options.onend?.();
        },
      },
    ).catch((e: unknown) => {
      if (ctrl.signal.aborted) return;
      failure = {
        imageId,
        words: `The analysis progress could not be read. ${apiErrorText(e)}`,
        unread: true,
      };
    });
    return () => ctrl.abort();
  });

  return {
    get ends(): number {
      return ended.imageId === options.imageId() ? ended.count : 0;
    },
    /** The state of the "Analyze again" run while it is active. */
    get running(): string | null {
      const words = status ? JOB_WORDS[status] : undefined;
      return mine && words ? `${mine.label}: ${words}.` : null;
    },
    /** Why a run failed, or that the progress could not be read (`unread`: it may be retried). */
    get problem(): { words: string; unread: boolean } | null {
      return failure?.imageId === options.imageId() ? failure : null;
    },
    /** An "Analyze again with" run was started or answered. */
    started(answer: VideoAnalyseStarted | VideoAnalyseSkipped): void {
      if (!('id' in answer)) return;
      failure = null;
      status = null;
      run = {
        imageId: options.imageId(),
        jobId: answer.id,
        label: answer.kind_label,
      };
    },
    retry(): void {
      failure = null;
      attempt += 1;
    },
  };
}

export type AnalysisFollow = ReturnType<typeof createAnalysisFollow>;
