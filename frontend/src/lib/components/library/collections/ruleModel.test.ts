import { describe, expect, it } from 'vitest';
import type { LibraryRule, RuleSchema } from '$contracts/ts/libraryWire';
import {
  addCondition,
  addGroup,
  canAddGroup,
  conditionAt,
  countConditions,
  depthOf,
  emptyRule,
  isComplete,
  removeAt,
  setField,
  setMatch,
  setValue,
} from './ruleModel';

const schema: RuleSchema = {
  version: 'library_rule/1',
  max_depth: 3,
  max_conditions: 4,
  fields: [
    {
      field: 'favourite',
      label: 'Favourite',
      value_kind: 'bool',
      operators: ['is'],
      value_source_url: null,
    },
    {
      field: 'class_name',
      label: 'Objects',
      value_kind: 'string_list',
      operators: ['contains_any', 'contains_all'],
      value_source_url: null,
    },
  ],
};

describe('rule edits', () => {
  it('starts from one test on the first field', () => {
    expect(emptyRule(schema)).toEqual({
      match: 'all',
      rules: [{ field: 'favourite', op: 'is', value: true }],
    });
  });

  it('adds a test and a nested group, and counts and measures them', () => {
    let rule = addCondition(emptyRule(schema), [], schema);
    rule = addGroup(rule, [], schema);
    expect(countConditions(rule)).toBe(3);
    expect(depthOf(rule)).toBe(2);
    expect(rule.rules[2]).toHaveProperty('group');
  });

  it('stops at the served limits', () => {
    let rule = emptyRule(schema);
    for (let i = 0; i < 6; i++) rule = addCondition(rule, [], schema);
    expect(countConditions(rule)).toBe(schema.max_conditions);
    // depth 3 allows a group in the root and one inside that, none inside the second.
    const deep = addGroup(addGroup(emptyRule(schema), [], schema), [1], schema);
    expect(depthOf(deep)).toBe(3);
    expect(canAddGroup(deep, [1, 1], schema)).toBe(false);
    expect(addGroup(deep, [1, 1], schema)).toBe(deep);
  });

  it('changing the field resets the operator and the value', () => {
    const rule = setValue(emptyRule(schema), [0], false);
    const next = setField(rule, [0], schema.fields[1]!);
    expect(conditionAt(next, [0])).toEqual({
      field: 'class_name',
      op: 'contains_any',
      value: [],
    });
  });

  it('sets the match of a nested group only', () => {
    const rule = addGroup(emptyRule(schema), [], schema);
    const next = setMatch(rule, [1], 'none');
    expect(next.match).toBe('all');
    expect((next.rules[1] as { group: LibraryRule }).group.match).toBe('none');
  });

  it('removing the last test of a nested group removes the group, never the last root test', () => {
    const rule = addGroup(emptyRule(schema), [], schema);
    const removed = removeAt(rule, [1, 0]);
    expect(removed.rules).toHaveLength(1);
    expect(removeAt(emptyRule(schema), [0])).toEqual(emptyRule(schema));
  });

  it('a rule with an empty list or a half-filled range is not complete', () => {
    const base = setField(
      addCondition(emptyRule(schema), [], schema),
      [1],
      schema.fields[1]!,
    );
    expect(isComplete(base)).toBe(false);
    expect(isComplete(setValue(base, [1], ['beach']))).toBe(true);
    expect(isComplete(setValue(base, [1], ['beach', '']))).toBe(false);
  });
});
