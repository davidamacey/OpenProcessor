import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import MemoryFacts from './MemoryFacts.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const fact = (label: string, value: string, over = {}) => ({
  label,
  value,
  person_id: null,
  place_key: null,
  ...over,
});

describe('the facts of a memory', () => {
  it('renders each served label and value as given', () => {
    const el = mountUi(MemoryFacts, {
      facts: [
        fact('Photos chosen for memories', '1,204'),
        fact('Busiest day', '12 June'),
      ],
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
        fact('Most photographed', 'Ana', { person_id: 'p/1' }),
        fact('Top place', 'Lisbon', { place_key: 'pt~lisbon' }),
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
