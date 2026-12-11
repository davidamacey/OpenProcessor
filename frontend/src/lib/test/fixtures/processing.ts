/**
 * Served `ProcessingView`s for tests. `processingServed.json` is the backend's own answer: each
 * view is built by `build_view` (`src/services/curation/processing_view.py`) with the words of
 * `src/domain/processing_words.py` and the backfill steps of `processing_backfill.py`, so a test
 * never invents a label, a preset or a sentence. Regenerate the file when a word, a preset or a
 * rule of the backend changes.
 */
import type {
  FeatureEffect,
  ProcessingStages,
  ProcessingView,
  StageRow,
} from '$contracts/ts/curationWire';
import served from './processingServed.json';

type ServedName =
  | 'library_full'
  | 'library_full_faces_off'
  | 'workspace_detect_cluster_label'
  | 'library_saved_with_backfill';

/** A deep copy of one served view, so a test may edit it. */
export function servedView(name: ServedName): ProcessingView {
  return structuredClone(served[name]) as ProcessingView;
}

export const ALL_STAGES: ProcessingStages = servedView('library_full').stages;

/** The served rows, with `on` following `stages` (the whole set when none is given). */
export function stageRows(stages: ProcessingStages = ALL_STAGES): StageRow[] {
  return servedView('library_full').stage_rows.map((row) => ({
    ...row,
    on: stages[row.stage],
  }));
}

export function effect(over: Partial<FeatureEffect> = {}): FeatureEffect {
  return {
    ...servedView('library_full').effects.find((e) => e.feature === 'text_search')!,
    ...over,
  };
}

/** The served library view of the Everything preset, with per-test overrides. */
export function processingView(over: Partial<ProcessingView> = {}): ProcessingView {
  const view = servedView('library_full');
  const stages = over.stages ?? view.stages;
  return { ...view, stage_rows: stageRows(stages), ...over };
}
