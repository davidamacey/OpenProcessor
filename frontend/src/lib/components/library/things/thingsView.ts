import type { MeaningGroup, MeaningItem } from '$contracts/ts/libraryWire';

export interface ThingSection {
  group: string;
  /** The served heading; null for things whose group the server did not name. */
  heading: string | null;
  items: MeaningItem[];
}

/** The page of things as sections: one per served group, in the order the groups were served,
 *  each holding its things in the served order. Things of a group the server did not name come
 *  last, with no heading. */
export function thingSections(
  items: readonly MeaningItem[],
  groups: readonly MeaningGroup[],
): ThingSection[] {
  const known = new Set(groups.map((g) => g.group));
  const sections: ThingSection[] = groups.map((g) => ({
    group: g.group,
    heading: g.label,
    items: items.filter((i) => i.group === g.group),
  }));
  const rest = items.filter((i) => !known.has(i.group));
  if (rest.length > 0) sections.push({ group: '', heading: null, items: rest });
  return sections.filter((s) => s.items.length > 0);
}
