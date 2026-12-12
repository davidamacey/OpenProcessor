/**
 * "Analyze again with...": which tasks to analyze the chosen videos with, the served preview of
 * what that does, and the confirm step when it would replace stored results.
 *
 * Thin by design. The tasks are the library's own default (`{library_default: true}`) or a set
 * the person picks in the same editor as the Processing page; the server counts the videos and
 * lists the results a run would replace or drop. A run that would lose something is sent only
 * with `confirm_losses` true, after the person saw the served rows; a 409 the preview did not
 * foresee (the videos changed meanwhile) lands on the same step with the rows of the 409.
 */
import type { VideoChoiceBody } from '$contracts/ts/curationWire';
import type {
  LibrarySelection,
  VideoAnalysePreview,
  VideoAnalyseRequest,
  VideoAnalyseSkipped,
  VideoAnalyseStarted,
  VideoReanalysisLoss,
} from '$contracts/ts/libraryWire';
import { ApiError, apiErrorText, structuredErrorCode } from '$lib/api_errors';
import { analyseVideos, previewAnalyseVideos } from '$lib/api_libraryVideo';
import {
  VideoProcessingEditor,
  type VideoProcessingDeps,
} from '$lib/processing/videoProcessingController.svelte';

export type AnalyseMode = 'default' | 'custom';
export type AnalyseStep = 'choose' | 'confirm';

export interface AnalyseWithDeps {
  analyse: (
    body: VideoAnalyseRequest,
    signal?: AbortSignal,
  ) => Promise<VideoAnalyseStarted | VideoAnalyseSkipped>;
  preview: (
    body: VideoAnalyseRequest,
    signal?: AbortSignal,
  ) => Promise<VideoAnalysePreview>;
  debounceMs: number;
}

const DEFAULT_DEPS: AnalyseWithDeps = {
  analyse: analyseVideos,
  preview: previewAnalyseVideos,
  debounceMs: 250,
};

const DROPS_OUTPUTS = 'reanalysis_drops_outputs';
const isAbort = (e: unknown): boolean => (e as Error)?.name === 'AbortError';

/** The served rows of a 409 `reanalysis_drops_outputs`, or null for any other error. */
function lossesOf(e: unknown): VideoReanalysisLoss[] | null {
  if (!(e instanceof ApiError) || structuredErrorCode(e.body) !== DROPS_OUTPUTS)
    return null;
  const detail = (e.body as { detail: { losses?: VideoReanalysisLoss[] } }).detail;
  return detail.losses ?? [];
}

export class AnalyseWith {
  mode = $state<AnalyseMode>('default');
  step = $state<AnalyseStep>('choose');
  /** The served preview of the request as it stands; null until it came back or after a refusal. */
  preview = $state.raw<VideoAnalysePreview | null>(null);
  previewing = $state(false);
  /** The served sentence of a request the preview refused. */
  refusal = $state<string | null>(null);
  /** The rows the confirm step shows. */
  losses = $state.raw<VideoReanalysisLoss[]>([]);
  starting = $state(false);
  error = $state<string | null>(null);
  started = $state.raw<VideoAnalyseStarted | VideoAnalyseSkipped | null>(null);
  /** The editor of the custom set: the same cycle as the Processing page, previewing through the server. */
  readonly editor: VideoProcessingEditor;

  #part: LibrarySelection;
  #deps: AnalyseWithDeps;
  #abort: AbortController | null = null;
  #timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    part: LibrarySelection,
    editorDeps?: VideoProcessingDeps,
    deps: AnalyseWithDeps = DEFAULT_DEPS,
  ) {
    this.#part = part;
    this.#deps = deps;
    this.editor = new VideoProcessingEditor(editorDeps);
  }

  /** The tasks the request carries: the library default, or what the person has set. */
  get choice(): VideoChoiceBody | { library_default: true } | null {
    return this.mode === 'default' ? { library_default: true } : this.editor.current;
  }

  /** The request body; the same text for the preview and the run, so a change means a new preview. */
  body(confirmLosses = false): VideoAnalyseRequest {
    return {
      selection: this.#part,
      missing_stage: null,
      choice: this.choice,
      confirm_losses: confirmLosses,
    };
  }

  get canStart(): boolean {
    return (
      !this.starting &&
      !this.previewing &&
      this.refusal === null &&
      this.preview !== null &&
      this.preview.videos > 0 &&
      (this.mode === 'default' || (this.choice !== null && !this.editor.refusal))
    );
  }

  setMode(mode: AnalyseMode): void {
    this.mode = mode;
    this.step = 'choose';
  }

  /** Asks the server what the request as it stands would do; call it when `body()` changes. */
  refreshPreview(): void {
    this.#cancel();
    if (this.choice === null) return;
    this.previewing = true;
    this.refusal = null;
    const ctl = new AbortController();
    this.#abort = ctl;
    const body = this.body();
    this.#timer = setTimeout(async () => {
      try {
        const answer = await this.#deps.preview(body, ctl.signal);
        if (ctl.signal.aborted) return;
        this.preview = answer;
      } catch (e) {
        if (isAbort(e) || ctl.signal.aborted) return;
        this.preview = null;
        this.refusal = apiErrorText(e);
      } finally {
        if (!ctl.signal.aborted) this.previewing = false;
      }
    }, this.#deps.debounceMs);
  }

  /** The Analyze button: the confirm step first when the preview lists losses, else the run. */
  async start(): Promise<void> {
    if (!this.canStart || !this.preview) return;
    if (this.preview.losses.length > 0) {
      this.losses = this.preview.losses;
      this.step = 'confirm';
      return;
    }
    await this.#send(false);
  }

  /** The confirm step's button: the same request with the losses confirmed. */
  confirm(): Promise<void> {
    return this.#send(true);
  }

  back(): void {
    this.step = 'choose';
  }

  async #send(confirmLosses: boolean): Promise<void> {
    if (this.starting) return;
    this.starting = true;
    this.error = null;
    try {
      this.started = await this.#deps.analyse(this.body(confirmLosses));
    } catch (e) {
      const rows = confirmLosses ? null : lossesOf(e);
      if (rows) {
        this.losses = rows;
        this.step = 'confirm';
      } else {
        this.error = apiErrorText(e);
      }
    } finally {
      this.starting = false;
    }
  }

  #cancel(): void {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
    this.#abort?.abort();
    this.#abort = null;
    this.previewing = false;
  }

  dispose(): void {
    this.#cancel();
    this.editor.dispose();
  }
}
