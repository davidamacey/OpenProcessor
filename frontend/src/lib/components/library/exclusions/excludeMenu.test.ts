import { describe, expect, it, vi } from 'vitest';
import type { PhotoDetail } from '$contracts/ts/libraryWire';
import ExcludedBanner from '$lib/components/library/exclusions/ExcludedBanner.svelte';
import ExcludedInfo from '$lib/components/library/exclusions/ExcludedInfo.svelte';
import {
  excludeClassItems,
  excludePersonItems,
} from '$lib/components/library/exclusions/excludeMenu';
import { SLOTS } from '$lib/library/slots';
import { mountUi } from '$lib/test/mountUi';

vi.mock('$lib/projectPaths', () => ({ projectHref: (p: string) => `/p/holiday${p}` }));

const person = {
  person_id: 'p1',
  name: null,
  hidden: false,
  photo_count: 1,
  cover_url: null,
  face_count: 1,
  suggested_count: 0,
  state: 'unnamed',
  revision: 1,
};

function photo(excluded_by: PhotoDetail['excluded_by']): PhotoDetail {
  return { excluded_by } as PhotoDetail;
}

describe('the Exclude entries', () => {
  it('link to the exclusions page with the subject filled in', () => {
    expect(excludePersonItems(person)).toMatchObject([
      { label: 'Exclude…', href: '/p/holiday/library/exclusions?new=person&person=p1' },
    ]);
    expect(excludeClassItems('wid get')).toMatchObject([
      {
        label: 'Exclude…',
        href: '/p/holiday/library/exclusions?new=class&class=wid+get',
      },
    ]);
  });

  it('are the fillers of the person and class mount points', () => {
    expect(SLOTS['person.menu']).toContain(excludePersonItems);
    expect(SLOTS['class.chip.menu']).toContain(excludeClassItems);
    expect(SLOTS['viewer.banner']).toContain(ExcludedBanner);
    expect(SLOTS['info.panel']).toContain(ExcludedInfo);
  });
});

describe('the excluded banner and the info panel section', () => {
  const rules = [
    { rule_id: 'r1', level: 'hide', reason_label: 'Ana' },
    { rule_id: 'r2', level: 'block', reason_label: 'Dated 1 to 30 June' },
  ];

  it('draw nothing for a photo no rule covers', () => {
    expect(mountUi(ExcludedBanner, { photo: photo([]) }).textContent?.trim()).toBe('');
    expect(mountUi(ExcludedInfo, { photo: photo([]) }).textContent?.trim()).toBe('');
  });

  it('say which rules cover the photo, by the served reason, and link to the one rule', () => {
    const one = mountUi(ExcludedBanner, { photo: photo([rules[0]]) });
    expect(one.textContent).toContain('Ana (hide)');
    expect(one.querySelector('a')?.getAttribute('href')).toBe(
      '/p/holiday/library/exclusions/r1',
    );
    const many = mountUi(ExcludedBanner, { photo: photo(rules) });
    expect(many.textContent).toContain('Ana (hide); Dated 1 to 30 June (block)');
    expect(many.querySelector('a')?.getAttribute('href')).toBe(
      '/p/holiday/library/exclusions',
    );
  });

  it('list each rule with its level in the info panel', () => {
    const section = mountUi(ExcludedInfo, { photo: photo(rules) });
    const links = [...section.querySelectorAll('li a')].map((a) => a.textContent);
    expect(links).toEqual(['Ana', 'Dated 1 to 30 June']);
    expect(section.textContent).toContain('Block');
  });
});
