import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { ExclusionRule } from '$contracts/ts/libraryWire';
import RuleRow from './RuleRow.svelte';
import { exclusionWords } from './exclusionWords.svelte';

function rule(over: Partial<ExclusionRule>): ExclusionRule {
  return {
    rule_id: 'r1',
    subject_kind: 'class',
    subject_label: 'bicycle',
    level: 'photo',
    enabled: true,
    n_excluded: 12,
    n_candidates: 5,
    n_waiting: 0,
    cover_url: null,
    ...over,
  } as ExclusionRule;
}

describe('RuleRow', () => {
  it('names each link and checkbox with what it opens, so rows with one label differ', () => {
    const el = mountUi(RuleRow, {
      rule: rule({ subject_label: 'Unnamed person', n_excluded: 12 }),
      busy: false,
      onenabled: () => undefined,
    });
    const name = (id: string) =>
      el.querySelector(`[data-testid="${id}"]`)!.getAttribute('aria-label');
    expect(name('rule-link')).toBe('Unnamed person, 12 photos left out, 5 to review');
    expect(name('rule-review-link')).toBe('Review 5 photos of Unnamed person');
    expect(name('rule-enabled')).toBe('Leave out photos of Unnamed person');
  });

  it('explains the level chip in a tooltip with the served help, so "Block" is not a riddle', () => {
    exclusionWords.keep({
      levels: [{ value: 'block', label: 'Block', help: 'Left out of everything.' }],
      subject_kinds: [],
      evidence: [],
      sweep_states: [],
    } as never);
    const el = mountUi(RuleRow, {
      rule: rule({ level: 'block' }),
      busy: false,
      onenabled: () => undefined,
    });
    const chip = [...el.querySelectorAll('.chip')].find(
      (c) => c.textContent?.trim() === 'Block',
    );
    expect(chip?.getAttribute('title')).toBe('Left out of everything.');
  });
});
