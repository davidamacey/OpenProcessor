/**
 * How a target's state is drawn: the server serves the tone (`BackupTarget.tone`), this maps the
 * four tones to an icon, a tint and a text colour, so no screen names a state to pick a look.
 * Each tone has its own icon, so the state never rests on colour alone.
 */
import type { BackupTarget } from '$contracts/ts/libraryWire';
import type { IconName } from '$components/ui/iconRegistry';

export const TARGET_TONES: Record<
  BackupTarget['tone'],
  { icon: IconName; box: string; iconClass: string }
> = {
  ok: {
    icon: 'circle-check',
    box: 'border-success-line bg-success-soft',
    iconClass: 'text-success-text',
  },
  warn: {
    icon: 'triangle-alert',
    box: 'border-warn-line bg-warn-soft',
    iconClass: 'text-warn-text',
  },
  bad: {
    icon: 'circle-x',
    box: 'border-danger-line bg-danger-soft',
    iconClass: 'text-danger-text',
  },
  neutral: { icon: 'info', box: 'border-line bg-surface-2', iconClass: 'text-fg-3' },
};

/** The chip tone of a served tone (a run's `tone`, a target's `tone`). */
export const CHIP_TONES: Record<
  BackupTarget['tone'],
  'success' | 'warn' | 'danger' | 'neutral'
> = { ok: 'success', warn: 'warn', bad: 'danger', neutral: 'neutral' };
