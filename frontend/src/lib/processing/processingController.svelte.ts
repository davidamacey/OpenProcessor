/**
 * `/settings/processing`: pick which stages new photos go through.
 *
 * Thin by design. The backend serves every decision (the rows, the presets, what each stage that
 * is off costs, which sets are refused), so nothing here knows a dependency: a pick or a toggle
 * is sent to the preview route as typed, and the screen shows the view that comes back. A
 * refused proposal shows its served sentence and turns Save off. A save carries the revision
 * read, and a 409 keeps the draft so the person can reload or keep their edits.
 */
import type {
  BackfillStep,
  FeatureEffect,
  ProcessingProposal,
  ProcessingStages,
  ProcessingUpdate,
  ProcessingView,
} from '$contracts/ts/curationWire';
import { getProcessing, previewProcessing, putProcessing } from '$lib/api_processing';
import type { StageName } from './skipStages';
import { ApiError, apiErrorText, structuredErrorCode } from '$lib/api_errors';

export type PresetName = ProcessingView['preset'];

export interface ProcessingDeps {
  get: (signal?: AbortSignal) => Promise<ProcessingView>;
  put: (body: ProcessingUpdate, signal?: AbortSignal) => Promise<ProcessingView>;
  preview: (body: ProcessingProposal, signal?: AbortSignal) => Promise<ProcessingView>;
  debounceMs: number;
}

const DEFAULT_DEPS: ProcessingDeps = {
  get: getProcessing,
  put: putProcessing,
  preview: previewProcessing,
  debounceMs: 250,
};

const isAbort = (e: unknown): boolean => (e as Error)?.name === 'AbortError';

export class ProcessingEditor {
  loading = $state(true);
  loadError = $state<string | null>(null);
  /** The saved choice, as the server last served it. */
  view = $state.raw<ProcessingView | null>(null);
  /** What the person asked for; null while nothing is changed. */
  draft = $state.raw<ProcessingProposal | null>(null);
  /** The server's view of the draft (null until a preview came back, or after a refusal). */
  preview = $state.raw<ProcessingView | null>(null);
  previewing = $state(false);
  /** The served sentence of a refused draft. */
  refusal = $state<string | null>(null);
  saving = $state(false);
  saveError = $state<string | null>(null);
  conflict = $state(false);
  /** What the last save offers for photos stored while a stage was off (served on the PUT only). */
  backfill = $state.raw<BackfillStep[]>([]);

  #deps: ProcessingDeps;
  #abort: AbortController | null = null;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #wake: (() => void) | null = null;

  constructor(deps: ProcessingDeps = DEFAULT_DEPS) {
    this.#deps = deps;
  }

  /** What the screen shows: the server's view of the draft when there is one, else the saved view. */
  get shown(): ProcessingView | null {
    return this.preview ?? this.view;
  }

  /** The stages as the person set them (their own draft, even while it is refused). */
  get stages(): ProcessingStages | null {
    return this.draft?.stages ?? this.shown?.stages ?? null;
  }

  /** The effects the server says are lost, in the order it served them. */
  get warnings(): FeatureEffect[] {
    return (this.shown?.effects ?? []).filter((e) => !e.available && !!e.sentence);
  }

  get dirty(): boolean {
    return this.draft !== null;
  }

  get canSave(): boolean {
    return (
      this.dirty &&
      !this.previewing &&
      !this.saving &&
      this.refusal === null &&
      this.preview !== null
    );
  }

  async load(signal?: AbortSignal): Promise<void> {
    this.loading = true;
    this.loadError = null;
    try {
      this.#adopt(await this.#deps.get(signal));
    } catch (e) {
      if (isAbort(e)) return;
      this.loadError = apiErrorText(e);
    } finally {
      this.loading = false;
    }
  }

  #adopt(next: ProcessingView): void {
    this.view = next;
    this.backfill = [];
    this.draft = null;
    this.preview = null;
    this.refusal = null;
    this.conflict = false;
  }

  pickPreset(name: PresetName): Promise<void> {
    return this.#propose({ preset: name, stages: null });
  }

  toggle(stage: StageName, on: boolean): Promise<void> {
    const base = this.stages;
    if (!base) return Promise.resolve();
    return this.#propose({ preset: null, stages: { ...base, [stage]: on } });
  }

  /** Drops the draft and shows the saved choice again. */
  discard(): void {
    this.#cancel();
    this.draft = null;
    this.preview = null;
    this.refusal = null;
    this.saveError = null;
    this.conflict = false;
  }

  #cancel(): void {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
    this.#wake?.();
    this.#wake = null;
    this.#abort?.abort();
    this.#abort = null;
    this.previewing = false;
  }

  async #propose(proposal: ProcessingProposal): Promise<void> {
    this.#cancel();
    this.backfill = [];
    this.draft = proposal;
    this.refusal = null;
    this.saveError = null;
    this.previewing = true;
    if (this.#deps.debounceMs > 0) {
      await new Promise<void>((done) => {
        this.#wake = done;
        this.#timer = setTimeout(done, this.#deps.debounceMs);
      });
      if (this.draft !== proposal) return;
    }
    const ctl = new AbortController();
    this.#abort = ctl;
    try {
      const answer = await this.#deps.preview(proposal, ctl.signal);
      if (ctl.signal.aborted) return;
      this.preview = answer;
    } catch (e) {
      if (isAbort(e) || ctl.signal.aborted) return;
      this.preview = null;
      this.refusal = apiErrorText(e);
    } finally {
      if (!ctl.signal.aborted) this.previewing = false;
    }
  }

  /** The PUT. The page calls it only after the person confirmed. */
  async save(): Promise<boolean> {
    if (!this.view || !this.draft || !this.canSave) return false;
    this.saving = true;
    this.saveError = null;
    this.conflict = false;
    try {
      const saved = await this.#deps.put({
        preset: this.draft.preset,
        stages: this.draft.stages,
        expected_revision: this.view.revision,
      });
      this.#adopt(saved);
      this.backfill = saved.backfill;
      return true;
    } catch (e) {
      this.saveError = apiErrorText(e);
      this.conflict =
        e instanceof ApiError && structuredErrorCode(e.body) === 'revision_conflict';
      return false;
    } finally {
      this.saving = false;
    }
  }

  /** After a 409: read the saved choice again and drop the draft. */
  async reload(): Promise<void> {
    await this.load();
  }

  dispose(): void {
    this.#cancel();
  }
}
