import type { ProjectFeaturesAnswer } from '$lib/types_project_features';

/** A served `GET .../settings/features` answer; words and options are the server's. */
export function featuresAnswer(
  over: Partial<ProjectFeaturesAnswer> = {},
): ProjectFeaturesAnswer {
  return {
    scores: 'off',
    semantic_search: true,
    viz_projection: false,
    select_diverse: false,
    generic_terms: [],
    non_object_terms: [],
    probe_actionable_min_confidence: 0.5,
    revision: 0,
    stored: false,
    settings: [
      { field: 'scores', label: 'Served scores', help: 'Served scores help.' },
      { field: 'semantic_search', label: 'Served search', help: 'Served search help.' },
      { field: 'viz_projection', label: 'Served map', help: 'Served map help.' },
      { field: 'select_diverse', label: 'Served diverse', help: 'Served diverse help.' },
      { field: 'generic_terms', label: 'Served generic', help: 'Served generic help.' },
      { field: 'non_object_terms', label: 'Served nonobj', help: 'Served nonobj help.' },
      {
        field: 'probe_actionable_min_confidence',
        label: 'Served confidence',
        help: 'Served confidence help.',
      },
    ],
    options: {
      scores: [
        { value: 'off', label: 'Served off' },
        { value: 'shadow', label: 'Served shadow' },
        { value: 'on', label: 'Served on' },
      ],
      probe_actionable_min_confidence: { minimum: 0, maximum: 1, default: 0.5 },
      max_terms: 200,
      max_term_length: 64,
    },
    ...over,
  };
}
