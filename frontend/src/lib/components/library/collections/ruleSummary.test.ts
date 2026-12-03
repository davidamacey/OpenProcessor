import { describe, expect, it } from 'vitest';
import type { LibraryRule, RuleFieldSpec } from '$contracts/ts/libraryWire';
import { ruleSummary } from './ruleSummary';

const fields: RuleFieldSpec[] = [
  {
    field: 'favourite',
    label: 'Favourite',
    value_kind: 'bool',
    operators: ['is'],
    value_source_url: null,
  },
  {
    field: 'camera_model',
    label: 'Camera',
    value_kind: 'string_list',
    operators: ['contains_any'],
    value_source_url: null,
  },
];

describe('ruleSummary', () => {
  it('writes each test with the schema label, the operator and the value', () => {
    const rule: LibraryRule = {
      match: 'all',
      rules: [
        { field: 'favourite', op: 'is', value: true },
        { field: 'camera_model', op: 'contains_any', value: ['Nikon D300', 'Canon R5'] },
      ],
    };
    expect(ruleSummary(rule, fields)).toBe(
      'Matches all of: Favourite is yes; Camera has any of Nikon D300, Canon R5',
    );
  });

  it('writes a date range as days, not as codes', () => {
    const rule: LibraryRule = {
      match: 'all',
      rules: [{ field: 'taken_at', op: 'between', value: ['2019-06-01', '2019-08-31'] }],
    };
    const withDates: RuleFieldSpec[] = [
      {
        field: 'taken_at',
        label: 'Date taken',
        value_kind: 'date_range',
        operators: ['between'],
        value_source_url: null,
      },
    ];
    const text = ruleSummary(rule, withDates, 'en-US').replace(/\s/g, ' ');
    expect(text).toBe('Matches photos where Date taken is between Jun 1 – Aug 31, 2019');
  });

  it('writes a group in brackets with its own match', () => {
    const rule: LibraryRule = {
      match: 'any',
      rules: [
        { field: 'favourite', op: 'is', value: false },
        {
          group: {
            match: 'none',
            rules: [{ field: 'favourite', op: 'is', value: true }],
          },
        },
      ],
    };
    expect(ruleSummary(rule, fields)).toBe(
      'Matches any of: Favourite is no; (none of: Favourite is yes)',
    );
  });

  it('uses the field code when the schema does not list it', () => {
    const rule: LibraryRule = {
      match: 'all',
      rules: [{ field: 'mystery', op: 'eq', value: 3 }],
    };
    expect(ruleSummary(rule, fields)).toBe('Matches photos where mystery is 3');
  });

  it('writes a rule of one test as a plain condition, not as "all of"', () => {
    const rule: LibraryRule = {
      match: 'all',
      rules: [{ field: 'favourite', op: 'is', value: true }],
    };
    expect(ruleSummary(rule, fields)).toBe('Matches photos where Favourite is yes');
  });
});
