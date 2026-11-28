/**
 * A rule as one sentence, for a person who is not editing it: "Matches all of: Favourite is yes;
 * Camera has any of Nikon D300, Canon R5". The labels and operators are the schema's and the
 * rule builder's; nothing here decides what a rule matches.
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

function parts(
  rule: LibraryRule,
  fields: readonly RuleFieldSpec[],
  locale?: string,
): string {
  const words = MATCH_WORDS[rule.match] ?? rule.match;
  const tests = rule.rules.map((node) => {
    if ('group' in node) return `(${parts(node.group, fields, locale)})`;
    const spec = fields.find((f) => f.field === node.field);
    const value = node.value;
    const words =
      spec?.value_kind === 'date_range' && Array.isArray(value) && value.length === 2
        ? formatDayRange(String(value[0]), String(value[1]), locale)
        : valueWords(value);
    return `${spec?.label ?? node.field} ${opLabel(node.op)} ${words}`;
  });
  return `${words}: ${tests.join('; ')}`;
}

export function ruleSummary(
  rule: LibraryRule,
  fields: readonly RuleFieldSpec[],
  locale?: string,
): string {
  return `Matches ${parts(rule, fields, locale)}`;
}
