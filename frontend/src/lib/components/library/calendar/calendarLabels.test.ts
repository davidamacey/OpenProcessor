import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  ALBUM_KIND_LABELS,
  ALBUM_MODE_LABELS,
  DECIDED_BY_LABELS,
  EVENT_KIND_FILTERS,
  EVENT_KIND_LABELS,
  MATCH_STATE_LABELS,
  PROVIDER_LABELS,
  STATUS_LABELS,
  THINGS_STATE_LABELS,
  VLM_TITLES_LABELS,
  formatMoment,
  formatSpan,
  languageName,
  regionName,
} from './calendarLabels';

const here = path.dirname(fileURLToPath(import.meta.url));
const schemas = JSON.parse(
  readFileSync(
    path.resolve(here, '../../../../../../contracts/openapi/library_models.json'),
    'utf-8',
  ),
).components.schemas as Record<
  string,
  { properties: Record<string, { enum?: string[]; anyOf?: { enum?: string[] }[] }> }
>;

const served = (model: string, field: string): string[] => {
  const prop = schemas[model]!.properties[field]!;
  return prop.enum ?? prop.anyOf!.flatMap((a) => a.enum ?? []);
};

describe('the words of the codes the server names', () => {
  it.each([
    ['providers', PROVIDER_LABELS, 'CalendarAccount', 'provider'],
    ['account states', STATUS_LABELS, 'CalendarAccount', 'status'],
    ['match states', MATCH_STATE_LABELS, 'CalendarMatchesQuery', 'state'],
    ['event kinds', EVENT_KIND_LABELS, 'EventCard', 'kind'],
    ['event kind filters', EVENT_KIND_FILTERS, 'EventCard', 'kind'],
    ['things states', THINGS_STATE_LABELS, 'MeaningStatus', 'state'],
    ['who decided a match', DECIDED_BY_LABELS, 'CalendarMatch', 'decided_by'],
    ['album kinds', ALBUM_KIND_LABELS, 'SmartAlbum', 'kind'],
    ['title writers', VLM_TITLES_LABELS, 'LibrarySettings', 'vlm_titles'],
  ])(
    '%s: one word for every code of the contract, and no other',
    (_n, labels, model, field) => {
      expect(Object.keys(labels).sort()).toEqual([...served(model, field)].sort());
    },
  );
});

describe('the modes of a calendar album', () => {
  it('has a word and a help line for every mode of the contract, and no other', () => {
    expect(Object.keys(ALBUM_MODE_LABELS).sort()).toEqual(
      [...served('SmartAlbum', 'mode')].sort(),
    );
    for (const m of Object.values(ALBUM_MODE_LABELS)) expect(m.help).not.toBe('');
  });
});

describe('dates and names', () => {
  it('a span inside one day names the day once, with both times', () => {
    const text = formatSpan('2026-06-13T10:02:00', '2026-06-13T18:40:00', 'en-GB');
    expect(text).toBe('13 Jun 2026, 10:02 to 18:40');
  });

  it('a span over several days names both days', () => {
    expect(formatSpan('2026-06-13T10:02:00', '2026-06-20T09:00:00', 'en-GB')).toBe(
      '13 Jun 2026 to 20 Jun 2026',
    );
  });

  it('a date with no time is the calendar day it names, in any time zone', () => {
    expect(formatSpan('2026-06-13', '2026-06-14', 'en-GB')).toBe(
      '13 Jun 2026 to 14 Jun 2026',
    );
  });

  it('a moment is read in the viewer locale and a missing one is a dash', () => {
    expect(formatMoment('2026-11-24T06:00:00Z', 'en-GB', 'UTC')).toBe(
      '24 Nov 2026, 06:00',
    );
    expect(formatMoment(null)).toBe('');
  });

  it('language and country codes read as names in the viewer locale', () => {
    expect(languageName('en', 'en')).toBe('English');
    expect(regionName('PT', 'en')).toBe('Portugal');
    expect(regionName('ZZZ9', 'en')).toBe('ZZZ9');
  });
});
