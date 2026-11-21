/**
 * The edits of a smart-album rule, as pure functions over the wire `LibraryRule`. A rule is
 * nested groups (all, any or none of their tests); a node is addressed by its path of indexes
 * from the root. The fields, operators and limits come from the served `RuleSchema`; nothing
 * here knows a field by name.
 */
import type {
  LibraryRule,
  RuleCondition,
  RuleFieldSpec,
  RuleGroup,
  RuleSchema,
} from '$contracts/ts/libraryWire';

export type RuleNode = RuleCondition | RuleGroup;
export type RulePath = readonly number[];
type Value = RuleCondition['value'];

export function isGroup(node: RuleNode): node is RuleGroup {
  return 'group' in node;
}

/** The value a freshly chosen field starts with, by the served `value_kind`. */
export function defaultValue(kind: string): Value {
  switch (kind) {
    case 'bool':
      return true;
    case 'number':
      return 0;
    case 'string_list':
      return [];
    case 'date_range':
      return ['', ''];
    default:
      return '';
  }
}

/** A test on `spec`: its first operator and the default value of its kind. */
export function newCondition(spec: RuleFieldSpec): RuleCondition {
  return {
    field: spec.field,
    op: spec.operators[0] ?? '',
    value: defaultValue(spec.value_kind),
  };
}

/** The rule a new smart album starts from: all of one test on the schema's first field. */
export function emptyRule(schema: RuleSchema): LibraryRule {
  const first = schema.fields[0];
  return { match: 'all', rules: first ? [newCondition(first)] : [] };
}

export function countConditions(rule: LibraryRule): number {
  return rule.rules.reduce((n, r) => n + (isGroup(r) ? countConditions(r.group) : 1), 0);
}

/** Group nesting: a rule with no group inside has depth 1. */
export function depthOf(rule: LibraryRule): number {
  return 1 + Math.max(0, ...rule.rules.map((r) => (isGroup(r) ? depthOf(r.group) : 0)));
}

/** The group at `path` (the root for an empty path). */
export function groupAt(rule: LibraryRule, path: RulePath): LibraryRule {
  let at = rule;
  for (const i of path) {
    const node = at.rules[i];
    if (!node || !isGroup(node)) throw new Error(`no group at ${path.join('.')}`);
    at = node.group;
  }
  return at;
}

/** A copy of `rule` with the group at `path` replaced by `edit(group)`. */
function editGroup(
  rule: LibraryRule,
  path: RulePath,
  edit: (g: LibraryRule) => LibraryRule,
): LibraryRule {
  if (path.length === 0) return edit(rule);
  const [i, ...rest] = path as number[];
  return {
    ...rule,
    rules: rule.rules.map((node, at) =>
      at === i && isGroup(node) ? { group: editGroup(node.group, rest, edit) } : node,
    ),
  };
}

/** Whether another test fits: the served `max_conditions`. */
export function canAddCondition(rule: LibraryRule, schema: RuleSchema): boolean {
  return countConditions(rule) < schema.max_conditions;
}

/** Whether a group may be added inside the group at `path`: the served `max_depth`, and room
 *  for the test the new group starts with. */
export function canAddGroup(
  rule: LibraryRule,
  path: RulePath,
  schema: RuleSchema,
): boolean {
  return path.length + 2 <= schema.max_depth && canAddCondition(rule, schema);
}

export function setMatch(rule: LibraryRule, path: RulePath, match: string): LibraryRule {
  return editGroup(rule, path, (g) => ({ ...g, match }));
}

export function addCondition(
  rule: LibraryRule,
  path: RulePath,
  schema: RuleSchema,
): LibraryRule {
  const first = schema.fields[0];
  if (!first || !canAddCondition(rule, schema)) return rule;
  return editGroup(rule, path, (g) => ({
    ...g,
    rules: [...g.rules, newCondition(first)],
  }));
}

export function addGroup(
  rule: LibraryRule,
  path: RulePath,
  schema: RuleSchema,
): LibraryRule {
  const first = schema.fields[0];
  if (!first || !canAddGroup(rule, path, schema)) return rule;
  const group: RuleGroup = { group: { match: 'all', rules: [newCondition(first)] } };
  return editGroup(rule, path, (g) => ({ ...g, rules: [...g.rules, group] }));
}

/** Removes the node at `path`; an emptied nested group goes with it. The last test of the
 *  root stays: a rule needs at least one. */
export function removeAt(rule: LibraryRule, path: RulePath): LibraryRule {
  if (path.length === 0) return rule;
  const parent = path.slice(0, -1);
  const index = path[path.length - 1]!;
  const next = editGroup(rule, parent, (g) => ({
    ...g,
    rules: g.rules.filter((_, i) => i !== index),
  }));
  if (parent.length > 0 && groupAt(next, parent).rules.length === 0) {
    return removeAt(next, parent);
  }
  return groupAt(next, []).rules.length === 0 ? rule : next;
}

function editCondition(
  rule: LibraryRule,
  path: RulePath,
  edit: (c: RuleCondition) => RuleCondition,
): LibraryRule {
  const parent = path.slice(0, -1);
  const index = path[path.length - 1]!;
  return editGroup(rule, parent, (g) => ({
    ...g,
    rules: g.rules.map((node, i) => (i === index && !isGroup(node) ? edit(node) : node)),
  }));
}

/** Another field: its first operator and a default value, since the old value fits no one. */
export function setField(
  rule: LibraryRule,
  path: RulePath,
  spec: RuleFieldSpec,
): LibraryRule {
  return editCondition(rule, path, () => newCondition(spec));
}

export function setOp(rule: LibraryRule, path: RulePath, op: string): LibraryRule {
  return editCondition(rule, path, (c) => ({ ...c, op }));
}

export function setValue(rule: LibraryRule, path: RulePath, value: Value): LibraryRule {
  return editCondition(rule, path, (c) => ({ ...c, value }));
}

/** The test at `path`, or null when the path names a group or nothing. */
export function conditionAt(rule: LibraryRule, path: RulePath): RuleCondition | null {
  const node = groupAt(rule, path.slice(0, -1)).rules[path[path.length - 1]!];
  return node && !isGroup(node) ? node : null;
}

/** Whether every test has a value the server can take: a rule with an empty list or a
 *  half-filled range is not sent. */
export function isComplete(rule: LibraryRule): boolean {
  return (
    rule.rules.length > 0 &&
    rule.rules.every((r) => (isGroup(r) ? isComplete(r.group) : conditionFilled(r)))
  );
}

function conditionFilled(c: RuleCondition): boolean {
  const v = c.value;
  if (typeof v === 'string') return v.trim() !== '';
  if (Array.isArray(v)) return v.length > 0 && v.every((x) => x !== '');
  return true;
}
