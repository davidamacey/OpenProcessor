/** The rows of System status: how the connection facts and the served service rows read. */
import type { GlobalHealth, SystemServiceRow, VlmHealth } from '$lib/types_health';

export interface StatusRow {
  id: string;
  name: string;
  /** How the state reads: the chip's tone, icon and word. */
  tone: 'success' | 'warn' | 'danger' | 'neutral';
  icon: 'check' | 'triangle-alert' | 'minus';
  word: string;
  /** What the API said about it. */
  detail: string | null;
  /** A second line that says what the service is for. */
  hint?: string;
}

const LEVEL_TONE = { ok: 'success', warning: 'warn', error: 'danger' } as const;
const LEVEL_ICON = {
  ok: 'check',
  warning: 'triangle-alert',
  error: 'triangle-alert',
} as const;

export function apiRow(health: GlobalHealth, ok: boolean): StatusRow {
  const version = health.version ? `Version ${health.version}` : null;
  return {
    id: 'api',
    name: 'API',
    tone: ok ? 'success' : 'danger',
    icon: ok ? 'check' : 'triangle-alert',
    word: ok ? 'Online' : 'Not reachable',
    detail: ok ? version : 'The API answers that it is down.',
  };
}

export function serviceRow(s: SystemServiceRow): StatusRow {
  return {
    id: s.key,
    name: s.label,
    tone: LEVEL_TONE[s.level],
    icon: LEVEL_ICON[s.level],
    word: s.level_label,
    detail: s.detail,
  };
}

/** A VLM that is not set up is not a fault (a library-only install has none by design);
 *  "Not reachable" is for a configured endpoint that does not answer. */
export function vlmRow(vlm: VlmHealth): StatusRow {
  const name = 'Labelling model (VLM)';
  if (vlm.configured === false) {
    return {
      id: 'vlm',
      name,
      tone: 'neutral',
      icon: 'minus',
      word: 'Not set up',
      detail: null,
      hint: 'Needed only for labelling in projects; turn on the vlm tier to use it.',
    };
  }
  return {
    id: 'vlm',
    name,
    tone: vlm.reachable ? 'success' : 'danger',
    icon: vlm.reachable ? 'check' : 'triangle-alert',
    word: vlm.reachable ? 'Online' : 'Not reachable',
    detail: [vlm.model, vlm.last_error ?? vlm.detail].filter(Boolean).join(': ') || null,
  };
}
