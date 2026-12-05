import { describe, expect, it, vi } from 'vitest';
import type { PhotoDetail } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import ExcludedBanner from './ExcludedBanner.svelte';
import { exclusionWords } from './exclusionWords.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/projectPaths', () => ({ projectHref: (p: string) => `/p/holiday${p}` }));

describe('ExcludedBanner', () => {
  it('shows each rule level as a chip with its served word, never as "(hide)" after the name', () => {
    exclusionWords.keep({
      levels: [
        { value: 'hide', label: 'Hide', help: 'Removed from every view.' },
        { value: 'block', label: 'Block', help: 'Never in memories.' },
      ],
      subject_kinds: [],
      evidence: [],
      sweep_states: [],
    } as never);
    const photo = {
      excluded_by: [
        { rule_id: 'a', reason_label: 'Ana', level: 'hide' },
        { rule_id: 'b', reason_label: 'June 1, 2019 to June 30, 2019', level: 'block' },
      ],
    } as unknown as PhotoDetail;
    const el = mountUi(ExcludedBanner, { photo });
    const text = el.querySelector('[data-testid="excluded-banner"]')!.textContent!;
    expect(text).not.toMatch(/\((hide|block)\)/);
    const chips = [...el.querySelectorAll('[data-testid="excluded-level"]')];
    expect(chips.map((c) => c.textContent!.trim())).toEqual(['Hide', 'Block']);
    expect(chips[0]!.getAttribute('title')).toBe('Removed from every view.');
  });
});
