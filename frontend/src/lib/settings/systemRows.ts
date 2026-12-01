/** The rows of System status: how a served service row reads. The words, counts and states are
 *  served (`GET /system/status`); this only picks the chip's tone and icon for a level. */
import type { SystemServiceRow } from '$lib/types_health';

export interface StatusRow {
  id: string;
  name: string;
  /** How the state reads: the chip's tone, icon and word. */
  tone: 'success' | 'warn' | 'danger' | 'neutral';
  icon: 'check' | 'triangle-alert' | 'minus';
  word: string;
  /** What the API said about it. */
  detail: string;
}

const LEVEL = {
  ok: { tone: 'success', icon: 'check' },
  warning: { tone: 'warn', icon: 'triangle-alert' },
  error: { tone: 'danger', icon: 'triangle-alert' },
  off: { tone: 'neutral', icon: 'minus' },
} as const;

export function serviceRow(s: SystemServiceRow): StatusRow {
  return {
    id: s.key,
    name: s.label,
    ...LEVEL[s.level],
    word: s.level_label,
    detail: s.detail,
  };
}
