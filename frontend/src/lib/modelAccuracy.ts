/**
 * How `/models` shows the accuracy a model's served precision costs. The engine decides (below 99% of the same
 * executor's FP32 score is a warning, MLPerf Inference's rule) and the status route serves the verdict and its
 * sentence; nothing here recomputes either.
 *
 * Three states: a warning (the served `warning`), a neutral "not measured" (`measured` false), and nothing: a
 * measurement at or above the bar, or an `accuracy` the route did not serve (older backend, or metrics unreadable).
 */

import type { ModelInfo } from '$lib/types_models';

export type AccuracyState = 'warning' | 'not_measured';

export interface AccuracyBadge {
  state: AccuracyState;
  text: string;
  /** The measurement behind a warning: set, metric, ratio and day, for the tooltip. */
  detail: string | null;
  className: string;
  icon: 'triangle-alert' | 'circle-help';
}

const WARNING = 'border-warn-line bg-warn-soft text-warn-text';
const NEUTRAL = 'border-line-strong bg-surface-0 text-fg-3';

export function accuracyBadge(model: Pick<ModelInfo, 'accuracy'>): AccuracyBadge | null {
  const a = model.accuracy;
  if (!a) return null;
  if (!a.measured) {
    return {
      state: 'not_measured',
      text: a.text,
      detail: null,
      className: NEUTRAL,
      icon: 'circle-help',
    };
  }
  if (!a.warning) return null;
  const share = a.ratio == null ? '' : `${(a.ratio * 100).toFixed(1)}% of FP32`;
  const detail = [a.dataset, share, a.measured_on ? `measured ${a.measured_on}` : '']
    .filter(Boolean)
    .join(' · ');
  return {
    state: 'warning',
    text: a.text,
    detail: detail || null,
    className: WARNING,
    icon: 'triangle-alert',
  };
}
