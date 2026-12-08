import { afterEach, describe, expect, it } from 'vitest';
import CollectionHits from '$lib/components/library/search/CollectionHits.svelte';
import { mountUi } from '$lib/test/mountUi';

afterEach(() => {
  document.body.textContent = '';
});

describe('CollectionHits', () => {
  it('draws nothing without hits', () => {
    const host = mountUi(CollectionHits, { hits: [] });
    expect(host.querySelector('[data-testid=search-collections]')).toBeNull();
  });

  it('shows the served kind word, title and matching line, each a link by its kind', () => {
    const host = mountUi(CollectionHits, {
      hits: [
        {
          kind: 'trip',
          kind_label: 'Journey',
          collection_id: 't1',
          title: 'Lisbon 2024',
          snippet: 'Pastel de nata',
          photo_count: 3,
          cover_url: null,
        },
        {
          kind: 'memory',
          kind_label: 'Story',
          collection_id: 'm1',
          title: 'Summer',
          snippet: null,
          photo_count: 3,
          cover_url: null,
        },
      ],
    });
    const rows = [
      ...host.querySelectorAll<HTMLAnchorElement>('[data-testid=collection-hit]'),
    ];
    expect(rows).toHaveLength(2);
    expect(rows[0]!.textContent).toContain('Journey');
    expect(rows[0]!.textContent).toContain('Lisbon 2024');
    expect(rows[0]!.textContent).toContain('Pastel de nata');
    expect(rows[0]!.getAttribute('href')).toMatch(/\/library\/events\/t1$/);
    expect(rows[1]!.getAttribute('href')).toMatch(/\/library\/memories\/m1$/);
    expect(rows[1]!.querySelector('[data-testid=collection-line]')).toBeNull();
  });
});
