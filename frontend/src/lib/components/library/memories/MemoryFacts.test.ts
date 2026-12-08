import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { FactItem } from '$contracts/ts/libraryWire';
import MemoryFacts from './MemoryFacts.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const fact = (label: string, value: string | number, over = {}): FactItem => ({
  key: `facts.${label}`,
  label,
  value,
  count: null,
  ref_kind: null,
  ref_id: null,
  ...over,
});

describe('the facts of a memory', () => {
  it('renders each served label and value as given', () => {
    const el = mountUi(MemoryFacts, {
      facts: [fact('Photos chosen for memories', 1204), fact('Busiest day', '12 June')],
    });
    const terms = [...el.querySelectorAll('dt')].map((n) => n.textContent);
    const values = [...el.querySelectorAll('dd')].map((n) => n.textContent!.trim());
    expect(terms).toEqual(['Photos chosen for memories', 'Busiest day']);
    expect(values).toEqual(['1,204', '12 June']);
    expect(el.querySelector('a')).toBeNull();
  });

  it('links a person to their screen and a place to its photos', () => {
    const el = mountUi(MemoryFacts, {
      facts: [
        fact('Most photographed', 'Ana', { ref_kind: 'person', ref_id: 'p/1' }),
        fact('Top place', 'Lisbon', { ref_kind: 'place', ref_id: 'pt~lisbon' }),
      ],
    });
    const hrefs = [...el.querySelectorAll('a')].map((a) => a.getAttribute('href')!);
    expect(hrefs[0]).toContain('/library/people/p%2F1');
    expect(hrefs[1]).toContain('place=pt');
  });

  it('shows nothing when the server states no facts', () => {
    const el = mountUi(MemoryFacts, { facts: [] });
    expect(el.querySelector('[data-testid="memory-facts"]')).toBeNull();
  });
});
