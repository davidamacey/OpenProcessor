/**
 * The words of the rule builder for what the server names in codes: the match of a group and
 * the operators of a test. A code the server adds later reads as its own words, spaced.
 */
const OPERATORS: Record<string, string> = {
  is: 'is',
  is_not: 'is not',
  eq: 'is',
  neq: 'is not',
  contains: 'contains',
  not_contains: 'does not contain',
  contains_any: 'has any of',
  contains_all: 'has all of',
  contains_none: 'has none of',
  between: 'is between',
  before: 'is before',
  after: 'is after',
  gt: 'is more than',
  gte: 'is at least',
  lt: 'is less than',
  lte: 'is at most',
  within: 'is inside',
};

export function opLabel(op: string): string {
  return OPERATORS[op] ?? op.replaceAll('_', ' ');
}

export const MATCHES = [
  { value: 'all', label: 'All of these' },
  { value: 'any', label: 'Any of these' },
  { value: 'none', label: 'None of these' },
] as const;
