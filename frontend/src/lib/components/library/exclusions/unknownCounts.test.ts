import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount, type Component } from 'svelte';
import type { ExclusionCoverage, ExclusionRule } from '$contracts/ts/libraryWire';
import CoveragePanel from './CoveragePanel.svelte';
import RuleRow from './RuleRow.svelte';

vi.mock('$lib/components/library/exclusions/exclusionWords.svelte', () => ({
  exclusionWords: {
    ensure: () => Promise.resolve(),
    kind: (c: string) => c,
    level: (c: string) => c,
    levelHelp: () => '',
    sweepState: (c: string) => c,
  },
  levelTone: () => 'neutral',
}));

let instance: ReturnType<typeof mount> | undefined;
let target: HTMLElement | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  target?.remove();
  instance = undefined;
  target = undefined;
});

function text<P extends Record<string, unknown>>(
  component: Component<P>,
  props: P,
): string {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(component, { target, props });
  flushSync();
  return target.textContent ?? '';
}

const RULE: ExclusionRule = {
  rule_id: 'r1',
  subject_kind: 'person',
  subject: { person_id: 'p1' },
  subject_label: 'Ana',
  level: 'hide',
  enabled: true,
  note: null,
  n_excluded: null,
  n_candidates: 2,
  n_waiting: null,
  revision: 1,
  updated_at: '2026-11-24T00:00:00+00:00',
} as ExclusionRule;

describe('a rule count that ran over its time budget (served null)', () => {
  it('is said to be unknown on the rule row, never 0', () => {
    const shown = text(RuleRow, { rule: RULE, busy: false, onenabled: vi.fn() });
    expect(shown).toContain('Too many to count quickly');
    expect(shown).not.toContain('0 photos left out');
    expect(shown).not.toContain('not processed yet');
  });

  it('is a dash on the coverage panel, never 0', () => {
    const coverage: ExclusionCoverage = {
      n_excluded: null,
      n_candidates: 2,
      n_reviewed: 1,
      n_waiting_faces: null,
      waiting_note: null,
      identity_note: null,
      last_sweep_at: null,
      last_sweep_state: null,
      thresholds: {},
      audit: [],
    } as ExclusionCoverage;
    const shown = text(CoveragePanel, { coverage });
    expect(shown).toContain('—');
    expect(shown).not.toContain('not processed yet');
  });

  it('shows the served note on why photos wait without end', () => {
    const coverage = {
      n_excluded: 0,
      n_candidates: 0,
      n_reviewed: 0,
      n_waiting_faces: 3,
      waiting_note: 'Face detection is off in this deployment.',
      identity_note: null,
      last_sweep_at: null,
      last_sweep_state: null,
      thresholds: {},
      audit: [],
    } as ExclusionCoverage;
    expect(text(CoveragePanel, { coverage })).toContain(
      'Face detection is off in this deployment.',
    );
  });

  it('shows the served note when the person carries little identity', () => {
    const coverage = {
      n_excluded: 4,
      n_candidates: 0,
      n_reviewed: 0,
      n_waiting_faces: 0,
      waiting_note: null,
      identity_note: 'Most faces in this group are small or blurred.',
      last_sweep_at: null,
      last_sweep_state: null,
      thresholds: {},
      audit: [],
    } as ExclusionCoverage;
    expect(text(CoveragePanel, { coverage })).toContain(
      'Most faces in this group are small or blurred.',
    );
  });
});
