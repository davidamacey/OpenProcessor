import { describe, expect, it } from 'vitest';
import {
  emptyDraft,
  requestOf,
  subjectOf,
} from '$lib/components/library/exclusions/ruleDraft';

describe('the rule form draft', () => {
  it('has no subject until the form names one', () => {
    for (const kind of [
      'person',
      'class',
      'text',
      'date_range',
      'annual_date',
      'place',
      'album',
    ] as const) {
      expect(subjectOf(emptyDraft(kind)), kind).toBeNull();
      expect(requestOf(emptyDraft(kind)), kind).toBeNull();
    }
  });

  it('builds the subject of each kind as the wire names it', () => {
    expect(subjectOf({ ...emptyDraft('person'), personId: 'p1' })).toEqual({
      person_id: 'p1',
    });
    expect(subjectOf({ ...emptyDraft('class'), className: 'widget' })).toEqual({
      class_name: 'widget',
    });
    expect(subjectOf({ ...emptyDraft('text'), text: '  invoice ' })).toEqual({
      text: 'invoice',
    });
    expect(subjectOf({ ...emptyDraft('album'), albumId: 'a1' })).toEqual({
      album_id: 'a1',
    });
    expect(subjectOf({ ...emptyDraft('place'), countryCode: 'PT' })).toEqual({
      country_code: 'PT',
      admin1: null,
      locality: null,
      bbox: null,
    });
  });

  it('wants both dates, in order, for a date range', () => {
    const base = emptyDraft('date_range');
    expect(subjectOf({ ...base, from: '2019-06-01' })).toBeNull();
    expect(subjectOf({ ...base, from: '2019-06-10', to: '2019-06-01' })).toBeNull();
    expect(subjectOf({ ...base, from: '2019-06-01', to: '2019-06-30' })).toEqual({
      from: '2019-06-01',
      to: '2019-06-30',
    });
    expect(subjectOf({ ...base, from: '2019-06-01', to: '2019-06-01' })).not.toBeNull();
  });

  it('takes a date of every year or a holiday, never both', () => {
    const base = emptyDraft('annual_date');
    expect(subjectOf({ ...base, month: '12', day: '24', span: '1' })).toEqual({
      month: 12,
      day: 24,
      span_days: 1,
      holiday: null,
    });
    expect(subjectOf({ ...base, month: '12' })).toBeNull();
    expect(subjectOf({ ...base, month: '13', day: '1' })).toBeNull();
    expect(subjectOf({ ...base, month: '2', day: '31' })).toBeNull();
    expect(subjectOf({ ...base, month: '12', day: '24', span: '31' })).toBeNull();
    expect(
      subjectOf({
        ...base,
        mode: 'holiday',
        holiday: 'Freedom Day',
        month: '4',
        day: '25',
      }),
    ).toEqual({ month: null, day: null, span_days: 0, holiday: 'Freedom Day' });
    expect(subjectOf({ ...base, mode: 'holiday' })).toBeNull();
  });

  it('makes the request with the level, the same for a preview and a save', () => {
    const draft = {
      ...emptyDraft('class'),
      className: 'widget',
      level: 'block' as const,
    };
    expect(requestOf(draft)).toEqual({
      subject_kind: 'class',
      subject: { class_name: 'widget' },
      level: 'block',
    });
  });
});
