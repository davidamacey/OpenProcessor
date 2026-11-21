/** What the People screen asks the server for: who, in what order, and whether hidden people are
 *  included. */
export interface PeopleFilter {
  sort: 'photos' | 'name' | 'recent';
  /** True: named people only; false: unnamed only; null: everyone. */
  named: boolean | null;
  includeHidden: boolean;
}

export const DEFAULT_PEOPLE_FILTER: PeopleFilter = {
  sort: 'photos',
  named: null,
  includeHidden: false,
};

/** True when the filter narrows the list from the default. */
export function isNarrowed(filter: PeopleFilter): boolean {
  return filter.named !== null || filter.includeHidden;
}
