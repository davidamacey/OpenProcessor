/**
 * `/settings/processing`: pick which stages new photos go through. The draft, preview and save
 * cycle is `ChoiceEditor`; this adds the photo proposals (a preset or one stage switched).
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
import { ChoiceEditor, type ChoiceDeps } from './choiceEditor.svelte';
import type { StageName } from './skipStages';

export type PresetName = ProcessingView['preset'];

export type ProcessingDeps = ChoiceDeps<
  ProcessingView,
  ProcessingProposal,
  ProcessingUpdate
>;

const DEFAULT_DEPS: ProcessingDeps = {
  get: getProcessing,
  put: putProcessing,
  preview: previewProcessing,
  debounceMs: 250,
};

export class ProcessingEditor extends ChoiceEditor<
  ProcessingView,
  ProcessingProposal,
  ProcessingUpdate,
  BackfillStep
> {
  constructor(deps: ProcessingDeps = DEFAULT_DEPS) {
    super(deps, {
      revisionOf: (view) => view.revision,
      toUpdate: (draft, revision) => ({
        preset: draft.preset,
        stages: draft.stages,
        expected_revision: revision,
      }),
      backfillOf: (view) => view.backfill,
    });
  }

  /** The stages as the person set them (their own draft, even while it is refused). */
  get stages(): ProcessingStages | null {
    return this.draft?.stages ?? this.shown?.stages ?? null;
  }

  /** The effects the server says are lost, in the order it served them. */
  get warnings(): FeatureEffect[] {
    return (this.shown?.effects ?? []).filter((e) => !e.available && !!e.sentence);
  }

  pickPreset(name: PresetName): Promise<void> {
    return this.propose({ preset: name, stages: null });
  }

  toggle(stage: StageName, on: boolean): Promise<void> {
    const base = this.stages;
    if (!base) return Promise.resolve();
    return this.propose({ preset: null, stages: { ...base, [stage]: on } });
  }
}
