import { describe, expect, it, vi } from 'vitest';
import type { GroupFact, PersonRelationFact } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import PersonRelations from './PersonRelations.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const often = (id: string, name: string | null, n_days = 5): PersonRelationFact => ({
  person_id: id,
  name,
  n_days,
  last_date: '2026-06-14',
});
const group = (members: [string, string | null][], n_days = 9): GroupFact => ({
  group_id: `g-${members.map((m) => m[0]).join('-')}`,
  members: members.map(([person_id, name]) => ({ person_id, name })),
  n_days,
});

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('what a person is with', () => {
  it('shows nothing before the library has seen anyone with them', () => {
    const el = mountUi(PersonRelations, {
      personId: 'p1',
      name: 'Ana',
      oftenWith: [],
      groups: [],
    });
    expect(q(el, 'person-relations')).toBeNull();
  });

  it('lists the people often with, each a link to their page with the days they share', () => {
    const el = mountUi(PersonRelations, {
      personId: 'p1',
      name: 'Ana',
      oftenWith: [often('p/2', 'Bruno', 12), often('p3', null, 1)],
      groups: [],
    });
    const links = [...q(el, 'person-often-with')!.querySelectorAll('a')];
    expect(links.map((a) => a.textContent!.replace(/\s+/g, ' ').trim())).toEqual([
      'Bruno 12 days',
      'Unnamed person 1 day',
    ]);
    expect(links[0].getAttribute('href')).toContain('/library/people/p%2F2');
    expect(links[0].title).toBe('Last together Jun 14, 2026');
    expect(q(el, 'person-groups')).toBeNull();
  });

  it('lists each group by its other members, as links, with the days together', () => {
    const el = mountUi(PersonRelations, {
      personId: 'p1',
      name: 'Ana',
      oftenWith: [],
      groups: [
        group([
          ['p1', 'Ana'],
          ['p2', 'Bruno'],
          ['p3', 'Carla'],
        ]),
      ],
    });
    const rows = q(el, 'person-groups')!.querySelectorAll('li');
    expect(rows).toHaveLength(1);
    expect([...rows[0].querySelectorAll('a')].map((a) => a.textContent!.trim())).toEqual([
      'Bruno',
      'Carla',
    ]);
    expect(rows[0].textContent).toContain('9 days together');
    expect(q(el, 'person-often-with')).toBeNull();
  });

  it('names the region and its two rows', () => {
    const el = mountUi(PersonRelations, {
      personId: 'p1',
      name: 'Ana',
      oftenWith: [often('p2', 'Bruno')],
      groups: [group([['p2', 'Bruno']])],
    });
    expect(q(el, 'person-relations')!.getAttribute('aria-label')).toBe('Who Ana is with');
    expect([...el.querySelectorAll('h2')].map((h) => h.textContent)).toEqual([
      'Often with',
      'Groups',
    ]);
  });
});

describe('what a person is with, polish', () => {
  it('draws each group in its own bordered box so two groups never read as one list', () => {
    const el = mountUi(PersonRelations, {
      personId: 'p1',
      name: 'Ana',
      oftenWith: [],
      groups: [
        group([
          ['p1', 'Ana'],
          ['p2', 'Bruno'],
        ]),
        group([
          ['p1', 'Ana'],
          ['p3', 'Carla'],
        ]),
      ],
    });
    const boxes = [...el.querySelectorAll('[data-testid="person-group"]')];
    expect(boxes).toHaveLength(2);
    for (const b of boxes) expect(b.className).toContain('border');
  });

  it('says on an unnamed chip that opening it is how to name them', () => {
    const el = mountUi(PersonRelations, {
      personId: 'p1',
      name: 'Ana',
      oftenWith: [often('p3', null)],
      groups: [
        group([
          ['p1', 'Ana'],
          ['p4', null],
        ]),
      ],
    });
    const links = [...el.querySelectorAll('a')];
    expect(links).toHaveLength(2);
    for (const a of links) expect(a.title).toContain('name them');
  });
});
