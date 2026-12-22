/**
 * The blur and cover spans of one video in the app (`GET {L}/videos/{image_id}/redaction`).
 *
 * The player may start only once every page is in: a stretch with no spans read yet would play
 * uncovered. A page that says `pending`, or a read that failed, leaves the video covered
 * (`status` is not `ready`). The spans are the server's; nothing here decides what is covered.
 */
import { getVideoRedaction } from '$lib/api_libraryVideo';
import { apiErrorText } from '$lib/api_errors';
import type { RedactSpan, VideoRedaction } from '$contracts/ts/libraryWire';

export interface VideoRedactionDeps {
  get: (imageId: string, fromS: number, signal?: AbortSignal) => Promise<VideoRedaction>;
}

type Status = 'loading' | 'ready' | 'pending' | 'failed';

/** A bound on the pages of one video (900 sampled frames each); a longer answer is refused. */
const MAX_PAGES = 500;

export function createVideoRedaction(
  imageId: string,
  deps: VideoRedactionDeps = { get: getVideoRedaction },
) {
  let status = $state<Status>('loading');
  let spans = $state.raw<RedactSpan[]>([]);
  let error = $state<string | null>(null);
  let abort: AbortController | null = null;

  async function read(
    signal: AbortSignal,
  ): Promise<{ spans: RedactSpan[]; pending: boolean }> {
    const all: RedactSpan[] = [];
    let from = 0;
    for (let pages = 0; pages < MAX_PAGES; pages++) {
      const page = await deps.get(imageId, from, signal);
      if (page.pending) return { spans: [], pending: true };
      all.push(...page.spans);
      if (page.next_from_s === null) return { spans: all, pending: false };
      if (page.next_from_s <= from)
        throw new Error('The redaction pages do not advance.');
      from = page.next_from_s;
    }
    throw new Error('The redaction has too many pages.');
  }

  return {
    get status() {
      return status;
    },
    get spans() {
      return spans;
    },
    get error() {
      return error;
    },

    /**
     * Read every page; read again after a failure, while pending, or once an analysis has ended.
     * A cover that is in place stays in place (and the player keeps its source) while it is read.
     */
    async load(): Promise<void> {
      abort?.abort();
      abort = new AbortController();
      const mine = abort;
      if (status !== 'ready') status = 'loading';
      error = null;
      try {
        const got = await read(mine.signal);
        if (mine.signal.aborted) return;
        spans = got.spans;
        status = got.pending ? 'pending' : 'ready';
      } catch (e) {
        if (mine.signal.aborted) return;
        spans = [];
        error = apiErrorText(e);
        status = 'failed';
      }
    },

    dispose(): void {
      abort?.abort();
    },
  };
}
