/**
 * The video section of `/settings/processing`: pick which tasks run on a library's videos, with
 * which detector, which of its classes to keep and how often a still is taken. The draft,
 * preview and save cycle is `ChoiceEditor`; this adds the video proposals. A change other than a
 * preset sends the whole stage set as served (the server names the preset it equals), and a new
 * detector clears the classes, which belong to the old one. Everything else is the server's.
 */
import type {
  VideoBackfillStep,
  VideoChoiceBody,
  VideoChoiceUpdate,
  VideoChoiceView,
} from '$contracts/ts/curationWire';
import {
  getVideoProcessing,
  previewVideoProcessing,
  putVideoProcessing,
} from '$lib/api_processingVideo';
import { ChoiceEditor, type ChoiceDeps } from './choiceEditor.svelte';

export type VideoStageName = keyof VideoChoiceView['stages'];
export type VideoPresetName = VideoChoiceView['preset'];

export type VideoProcessingDeps = ChoiceDeps<
  VideoChoiceView,
  VideoChoiceBody,
  VideoChoiceUpdate
>;

const DEFAULT_DEPS: VideoProcessingDeps = {
  get: getVideoProcessing,
  put: putVideoProcessing,
  preview: previewVideoProcessing,
  debounceMs: 250,
};

export class VideoProcessingEditor extends ChoiceEditor<
  VideoChoiceView,
  VideoChoiceBody,
  VideoChoiceUpdate,
  VideoBackfillStep
> {
  constructor(deps: VideoProcessingDeps = DEFAULT_DEPS) {
    super(deps, {
      revisionOf: (view) => view.revision,
      toUpdate: (draft, revision) => ({ ...draft, expected_revision: revision }),
      backfillOf: (view) => view.backfill,
    });
  }

  /** What the person has now: their own draft, even while it is refused, else the served view. */
  get current(): VideoChoiceBody | null {
    if (this.draft) return this.draft;
    const v = this.shown;
    if (!v) return null;
    return {
      preset: null,
      stages: v.stages,
      detector: v.detector,
      classes: v.classes,
      sample_every_s: v.sample_every_s,
      keep_stills: v.keep_stills,
    };
  }

  /** The stages as the person set them. */
  get stages(): VideoChoiceView['stages'] | null {
    return this.draft?.stages ?? this.shown?.stages ?? null;
  }

  pickPreset(name: VideoPresetName): Promise<void> {
    const now = this.current;
    if (!now) return Promise.resolve();
    return this.propose({ ...now, preset: name, stages: null });
  }

  toggle(stage: VideoStageName, on: boolean): Promise<void> {
    return this.#change((now) => ({ ...now, stages: { ...now.stages!, [stage]: on } }));
  }

  setDetector(model: string | null): Promise<void> {
    return this.#change((now) => ({ ...now, detector: model, classes: [] }));
  }

  /** Turns one class name of the detector on or off; none on keeps every class. */
  toggleClass(name: string, on: boolean): Promise<void> {
    return this.#change((now) => ({
      ...now,
      classes: on
        ? [...now.classes.filter((c) => c !== name), name]
        : now.classes.filter((c) => c !== name),
    }));
  }

  setInterval(seconds: number): Promise<void> {
    return this.#change((now) => ({ ...now, sample_every_s: seconds }));
  }

  setKeepStills(keep: boolean): Promise<void> {
    return this.#change((now) => ({ ...now, keep_stills: keep }));
  }

  #change(edit: (now: VideoChoiceBody) => VideoChoiceBody): Promise<void> {
    const now = this.current;
    const stages = this.stages;
    if (!now || !stages) return Promise.resolve();
    return this.propose(edit({ ...now, preset: null, stages }));
  }
}
