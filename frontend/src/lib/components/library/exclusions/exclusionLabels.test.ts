import { describe, expect, it } from 'vitest';
import contract from '$contracts/openapi/library_models.json';
import {
  EVIDENCE_LABELS,
  LEVELS,
  SUBJECT_KINDS,
  SWEEP_STATE_LABELS,
  kindLabel,
  levelLabel,
  newRulePath,
} from '$lib/components/library/exclusions/exclusionLabels';

type Field = { enum?: string[]; anyOf?: { enum?: string[] }[] };
const schemas = contract.components.schemas as unknown as Record<
  string,
  { properties: Record<string, Field> }
>;

function codes(schema: string, field: string): string[] {
  const p = schemas[schema].properties[field];
  return p.enum ?? p.anyOf?.find((a) => a.enum)?.enum ?? [];
}

describe('the words of the exclusion screens', () => {
  it('name every level, kind, evidence and sweep result the contract has, and no other', () => {
    expect(LEVELS.map((l) => l.value)).toEqual(codes('ExclusionRule', 'level'));
    expect(SUBJECT_KINDS.map((k) => k.value)).toEqual(
      codes('ExclusionRule', 'subject_kind'),
    );
    expect(Object.keys(EVIDENCE_LABELS)).toEqual(codes('CandidateEvidence', 'kind'));
    expect(Object.keys(SWEEP_STATE_LABELS)).toEqual(
      codes('ExclusionCoverage', 'last_sweep_state'),
    );
  });

  it('gives each level and kind a sentence-case label and says what the level does', () => {
    for (const l of LEVELS) {
      expect(l.label).toMatch(/^[A-Z][a-z]+( [a-z]+)*$/);
      expect(l.help.length).toBeGreaterThan(20);
    }
    expect(levelLabel('hide')).toBe('Hide');
    expect(kindLabel('annual_date')).toBe('Every year');
  });

  it('builds the link that opens the rule form with a subject filled in', () => {
    expect(newRulePath('person', 'p 1')).toBe(
      '/library/exclusions?new=person&person=p+1',
    );
    expect(newRulePath('class', 'widget')).toBe(
      '/library/exclusions?new=class&class=widget',
    );
  });
});
