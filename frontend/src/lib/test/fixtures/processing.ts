/** A served `ProcessingView` for tests: ten stage rows, the presets, effects and linked rows. */
import type {
  FeatureEffect,
  ProcessingStages,
  ProcessingView,
  StageRow,
} from '$contracts/ts/curationWire';

export const ALL_STAGES: ProcessingStages = {
  detect: true,
  region: true,
  embed_crops: true,
  embed_frame: true,
  faces: true,
  ocr: true,
  near_duplicates: true,
  signals: true,
  clustering: true,
  previews: true,
};

const LABELS: Record<keyof ProcessingStages, string> = {
  detect: 'Find objects',
  region: 'Find regions',
  embed_crops: 'Vectors for objects',
  embed_frame: 'Vectors for whole photos',
  faces: 'Find faces',
  ocr: 'Read text',
  near_duplicates: 'Group duplicates',
  signals: 'Measure colors and sharpness',
  clustering: 'Cluster objects',
  previews: 'Make previews',
};

export function stageRows(stages: ProcessingStages = ALL_STAGES): StageRow[] {
  return (Object.keys(LABELS) as (keyof ProcessingStages)[]).map((stage) => ({
    stage,
    label: LABELS[stage],
    description: `Served description of ${stage}.`,
    on: stages[stage],
    available: true,
    unavailable_reason: null,
    needs: stage === 'faces' ? ['embed_frame'] : [],
    needed_by: stage === 'embed_frame' ? ['faces'] : [],
    note: null,
  }));
}

export function effect(over: Partial<FeatureEffect> = {}): FeatureEffect {
  return {
    feature: 'text_search',
    label: 'Text in photos',
    available: true,
    sentence: null,
    needs: ['ocr'],
    ...over,
  };
}

export function processingView(over: Partial<ProcessingView> = {}): ProcessingView {
  const stages = over.stages ?? ALL_STAGES;
  return {
    kind: 'library',
    preset: 'full',
    stages,
    revision: 3,
    stage_rows: stageRows(stages),
    presets: [
      {
        name: 'full',
        label: 'Everything',
        description: 'Every stage runs.',
        stages: ALL_STAGES,
        available: true,
        unavailable_reason: null,
      },
      {
        name: 'like_immich',
        label: 'Like Immich',
        description: 'The processing Immich does.',
        stages: { ...ALL_STAGES, detect: false, clustering: false },
        available: true,
        unavailable_reason: null,
      },
      {
        name: 'detect_cluster_label',
        label: 'Detect, cluster, label',
        description: 'Needs a workspace.',
        stages: null,
        available: false,
        unavailable_reason: 'Only a workspace can use this.',
      },
      {
        name: 'custom',
        label: 'Custom',
        description: 'Your own set.',
        stages: null,
        available: true,
        unavailable_reason: null,
      },
    ],
    effects: [effect()],
    linked: [
      {
        key: 'identity_text',
        on: false,
        sentence: 'Text on objects is set in its own section.',
        section: 'identity_text',
      },
      {
        key: 'video',
        on: null,
        sentence: 'Video follows the video settings.',
        section: null,
      },
    ],
    always: [
      { key: 'decode', label: 'Decode' },
      { key: 'thumbnails', label: 'Thumbnails' },
      { key: 'metadata', label: 'Metadata' },
    ],
    staged: false,
    ...over,
  };
}
