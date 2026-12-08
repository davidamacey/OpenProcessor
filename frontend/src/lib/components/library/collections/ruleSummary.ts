/**
 * A rule as one sentence, for a person who is not editing it: "Matches photos where Favourite is
 * yes" for one test, "Matches all of: Favourite is yes; Camera has any of Nikon D300, Canon R5"
 * for several. The labels and operators are the schema's and the rule builder's; nothing here
 * decides what a rule matches.
 */
import type {
  LibraryRule,
  RuleCondition,
  RuleFieldSpec,
} from '$contracts/ts/libraryWire';
import { formatDayRange } from '$lib/format/date';
import { opLabel } from './ruleLabels';

const MATCH_WORDS: Record<string, string> = {
  all: 'all of',
  any: 'any of',
  none: 'none of',
};

function valueWords(value: RuleCondition['value']): string {
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (Array.isArray(value)) {
    return value.every(Array.isArray) ? 'an area on the map' : value.join(', ');
  }
  return String(value);
}

function testWords(
  node: RuleCondition,
  fields: readonly RuleFieldSpec[],
  locale?: string,
): string {
  const spec = fields.find((f) => f.field === node.field);
  const value = node.value;
  const words =
    spec?.value_kind === 'date_range' && Array.isArray(value) && value.length === 2
      ? formatDayRange(String(value[0]), String(value[1]), locale)
      : valueWords(value);
  return `${spec?.label ?? node.field} ${opLabel(node.op)} ${words}`;
}

function parts(
  rule: LibraryRule,
  fields: readonly RuleFieldSpec[],
  locale?: string,
): string {
  const words = MATCH_WORDS[rule.match] ?? rule.match;
  const tests = rule.rules.map((node) =>
    'group' in node
      ? `(${parts(node.group, fields, locale)})`
      : testWords(node, fields, locale),
  );
  return `${words}: ${tests.join('; ')}`;
}

export function ruleSummary(
  rule: LibraryRule,
  fields: readonly RuleFieldSpec[],
  locale?: string,
): string {
  // "all of" and "any of" mean nothing for one test.
  const only = rule.rules.length === 1 ? rule.rules[0] : undefined;
  if (only && !('group' in only) && (rule.match === 'all' || rule.match === 'any')) {
    return `Matches photos where ${testWords(only, fields, locale)}`;
  }
  return `Matches ${parts(rule, fields, locale)}`;
}
