import { describe, expect, it } from 'vitest';
import type { MeaningItem } from '$contracts/ts/libraryWire';
import { thingSections } from '$components/library/things/thingsView';

const item = (id: string, group: string): MeaningItem => ({
  meaning_id: id,
  name: id,
  label: id,
  kind: 'theme',
  group,
  count: 1,
  count_capped: false,
  threshold: 'measured',
  cover_url: null,
  redact: [],
  redact_pending: false,
});

describe('thingSections', () => {
  it('keeps the served group order and the served item order inside a group', () => {
    const sections = thingSections(
      [item('a', 'nature'), item('b', 'pets'), item('c', 'nature')],
      [
        { group: 'pets', label: 'Pets' },
        { group: 'nature', label: 'Nature' },
      ],
    );
    expect(sections.map((s) => [s.heading, s.items.map((i) => i.meaning_id)])).toEqual([
      ['Pets', ['b']],
      ['Nature', ['a', 'c']],
    ]);
  });

  it('drops a served group that holds nothing yet, and puts an unnamed group last without a heading', () => {
    const sections = thingSections(
      [item('a', 'city'), item('b', 'other')],
      [
        { group: 'pets', label: 'Pets' },
        { group: 'city', label: 'City' },
      ],
    );
    expect(sections.map((s) => s.heading)).toEqual(['City', null]);
  });
});
