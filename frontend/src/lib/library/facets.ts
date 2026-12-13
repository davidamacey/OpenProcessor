/**
 * What a facet value means as a library filter term. The server counts the values of a field
 * among the photos the filter keeps (`Facets`); picking one narrows the filter by it, picking
 * it again takes it out. The year is the one value that is two terms (the first and the last
 * day of the year).
 */
import type { Facets, FacetValue, LibraryFilter } from '$contracts/ts/libraryWire';
import { formatBytes } from '$lib/format/bytes';
import { formatDay, formatDayRange } from '$lib/format/date';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';

/** The facet fields the search screen asks for (`FacetField` without the people slot). */
export const FACET_FIELDS = [
  { field: 'year', title: 'Year' },
  { field: 'class_name', title: 'Objects' },
  { field: 'place_country', title: 'Country' },
  { field: 'camera_model', title: 'Camera' },
  { field: 'lens_model', title: 'Lens' },
  { field: 'keyword', title: 'Keyword' },
] as const;
export type FacetFieldName = (typeof FACET_FIELDS)[number]['field'];

/** The list a field's values live in; the year is not one. */
type ListKey = 'class_name' | 'place' | 'camera_model' | 'lens_model' | 'keyword';
const LIST_OF: Record<Exclude<FacetFieldName, 'year'>, ListKey> = {
  class_name: 'class_name',
  place_country: 'place',
  camera_model: 'camera_model',
  lens_model: 'lens_model',
  keyword: 'keyword',
};

/** The served values of one field, most photos first as the server sends them. The generated
 *  type leaves a field's value list untyped (`Record<string, unknown>`); the wire model is
 *  `dict[str, list[FacetValue]]`. */
export function valuesOf(facets: Facets, field: FacetFieldName): FacetValue[] {
  return (facets.fields[field] as FacetValue[] | undefined) ?? [];
}

/** How many values a field has in all, as the server counted them before it cut the list; the
 *  served values when the answer carries no count. */
export function totalOf(facets: Facets, field: FacetFieldName): number {
  return facets.values_total[field] ?? valuesOf(facets, field).length;
}

const yearStart = (year: string): string => `${year}-01-01`;
const yearEnd = (year: string): string => `${year}-12-31`;

/** The year a filter is narrowed to, when its dates are exactly one calendar year. */
function yearOf(filter: LibraryFilter): string | null {
  const from = filter.taken_from;
  if (!from || !/^\d{4}-01-01$/.test(from)) return null;
  const year = from.slice(0, 4);
  return filter.taken_to === yearEnd(year) ? year : null;
}

export function isFacetOn(
  filter: LibraryFilter,
  field: FacetFieldName,
  value: string,
): boolean {
  if (field === 'year') return yearOf(filter) === value;
  return filter[LIST_OF[field]]?.includes(value) ?? false;
}

/** The filter with `value` of `field` turned on, or off when it was on. */
export function toggleFacet(
  filter: LibraryFilter,
  field: FacetFieldName,
  value: string,
): LibraryFilter {
  const on = isFacetOn(filter, field, value);
  if (field === 'year') {
    return {
      ...filter,
      taken_from: on ? null : yearStart(value),
      taken_to: on ? null : yearEnd(value),
    };
  }
  const key = LIST_OF[field];
  const rest = (filter[key] ?? []).filter((v) => v !== value);
  const next = on ? rest : [...rest, value];
  return { ...filter, [key]: next.length > 0 ? next : null };
}

/** One applied term of the filter, as a chip: what to call it and the filter without it. */
export interface FilterTerm {
  id: string;
  /** An object class shows as a `ClassChip`; any other term as a plain chip. */
  kind: 'class' | 'other';
  /** What the value is ("Object", "Camera"); null for a term that names itself ("Map area"). */
  kindLabel: string | null;
  label: string;
  without: LibraryFilter;
}

/** The chip text of a term: "Object: widget", "Camera: Model A", "Map area". */
export function termText(term: Pick<FilterTerm, 'kindLabel' | 'label'>): string {
  return term.kindLabel ? `${term.kindLabel}: ${term.label}` : term.label;
}

/** Names a served value ("country:PT" is "Portugal"), from what the server has said so far. */
export type LabelOf = (field: string, value: string) => string | undefined;

const LIST_LABELS: Record<
  ListKey | 'person',
  { field: string; fallback: string; kindLabel: string }
> = {
  class_name: { field: 'class_name', fallback: '', kindLabel: 'Object' },
  place: { field: 'place_country', fallback: 'Selected place', kindLabel: 'Place' },
  camera_model: { field: 'camera_model', fallback: '', kindLabel: 'Camera' },
  lens_model: { field: 'lens_model', fallback: '', kindLabel: 'Lens' },
  keyword: { field: 'keyword', fallback: '', kindLabel: 'Keyword' },
  person: { field: 'person', fallback: 'Selected person', kindLabel: 'Person' },
};

function datesText(from: string | null, to: string | null): string {
  if (from && to) return formatDayRange(from, to);
  return from ? `from ${formatDay(from)}` : `until ${formatDay(to)}`;
}

function sizeText(min: number | null, max: number | null): string {
  if (min !== null && max !== null) return `${formatBytes(min)} to ${formatBytes(max)}`;
  return min !== null ? `at least ${formatBytes(min)}` : `at most ${formatBytes(max)}`;
}

/** "ABC123", or "ABC123 (close)" for a search that is not the whole plate: the match word is served. */
function plateLabel(filter: LibraryFilter): string {
  const match = filter.plate_text_match;
  const word = match && match !== 'exact' ? plateTextWords.match(match).label : null;
  return word
    ? `${filter.plate_text} (${word.toLowerCase()})`
    : (filter.plate_text ?? '');
}

/** The chips of the eyes and smile terms. */
function expressionTerms(filter: LibraryFilter): FilterTerm[] {
  const out: FilterTerm[] = [];
  if (filter.eyes) {
    out.push({
      id: 'eyes',
      kind: 'other',
      kindLabel: 'Eyes',
      label: filter.eyes === 'open' ? 'Open' : 'Closed',
      without: { ...filter, eyes: null },
    });
  }
  if (filter.smiling !== null) {
    out.push({
      id: 'smiling',
      kind: 'other',
      kindLabel: 'Smile',
      label: filter.smiling ? 'Smiling' : 'Not smiling',
      without: { ...filter, smiling: null },
    });
  }
  return out;
}

/** The chips of the folder, the colours, the file size, a plate text and a grouped filter. */
function browseTerms(filter: LibraryFilter, labelOf: LabelOf): FilterTerm[] {
  const out: FilterTerm[] = [];
  if (filter.folder) {
    out.push({
      id: `folder:${filter.folder}`,
      kind: 'other',
      kindLabel: 'Folder',
      label: filter.folder,
      without: { ...filter, folder: null },
    });
  }
  for (const name of filter.colour ?? []) {
    const rest = (filter.colour ?? []).filter((c) => c !== name);
    out.push({
      id: `colour:${name}`,
      kind: 'other',
      kindLabel: 'Color',
      label: labelOf('colour', name) ?? name,
      without: { ...filter, colour: rest.length > 0 ? rest : null },
    });
  }
  if (filter.size_min_bytes !== null || filter.size_max_bytes !== null) {
    out.push({
      id: 'size',
      kind: 'other',
      kindLabel: 'File size',
      label: sizeText(filter.size_min_bytes, filter.size_max_bytes),
      without: { ...filter, size_min_bytes: null, size_max_bytes: null },
    });
  }
  if (filter.plate_text) {
    out.push({
      id: 'plate',
      kind: 'other',
      kindLabel: 'Plate text',
      label: plateLabel(filter),
      without: { ...filter, plate_text: null, plate_text_match: null },
    });
  }
  if (filter.plate_text_to_check) {
    out.push({
      id: 'plate-check',
      kind: 'other',
      kindLabel: 'Plate text',
      label: plateTextWords.control('to_check').label,
      without: { ...filter, plate_text_to_check: null },
    });
  }
  out.push(...expressionTerms(filter));
  if (filter.rule) {
    out.push({
      id: 'rule',
      kind: 'other',
      kindLabel: null,
      label: 'Grouped filter',
      without: { ...filter, rule: null },
    });
  }
  return out;
}

/** The terms a filter applies, in the order the chips show them. */
export function filterTerms(filter: LibraryFilter, labelOf: LabelOf): FilterTerm[] {
  const out = [...dateTerms(filter)];
  for (const [key, { field, fallback, kindLabel }] of Object.entries(LIST_LABELS) as [
    ListKey | 'person',
    { field: string; fallback: string; kindLabel: string },
  ][]) {
    for (const value of filter[key] ?? []) {
      const rest = (filter[key] ?? []).filter((v) => v !== value);
      out.push({
        id: `${key}:${value}`,
        kind: key === 'class_name' ? 'class' : 'other',
        kindLabel,
        label:
          key === 'class_name' ? value : (labelOf(field, value) ?? (fallback || value)),
        without: { ...filter, [key]: rest.length > 0 ? rest : null },
      });
    }
  }
  out.push(...namedTerms(filter, labelOf), ...browseTerms(filter, labelOf));
  if (filter.geo_bbox) {
    out.push({
      id: 'bbox',
      kind: 'other',
      kindLabel: null,
      label: 'Map area',
      without: { ...filter, geo_bbox: null },
    });
  }
  return out;
}

/** The chip of a whole calendar year, or of any other span of dates. */
function dateTerms(filter: LibraryFilter): FilterTerm[] {
  const year = yearOf(filter);
  if (!year && !filter.taken_from && !filter.taken_to) return [];
  return [
    {
      id: year ? `year:${year}` : 'dates',
      kind: 'other',
      kindLabel: year ? 'Year' : 'Dates',
      label: year ?? datesText(filter.taken_from, filter.taken_to),
      without: { ...filter, taken_from: null, taken_to: null },
    },
  ];
}

/** The chips of the album and of the words searched for in photos. */
function namedTerms(filter: LibraryFilter, labelOf: LabelOf): FilterTerm[] {
  const out: FilterTerm[] = [];
  if (filter.album) {
    out.push({
      id: `album:${filter.album}`,
      kind: 'other',
      kindLabel: 'Album',
      label: labelOf('album', filter.album) ?? 'Selected album',
      without: { ...filter, album: null },
    });
  }
  if (filter.text) {
    out.push({
      id: 'text',
      kind: 'other',
      kindLabel: 'Text',
      label: filter.text,
      without: { ...filter, text: null },
    });
  }
  return out;
}

const LIST_KEYS = [
  'class_name',
  'place',
  'camera_model',
  'lens_model',
  'keyword',
  'person',
] as const;

/**
 * The filter with a picked suggestion's own filter added: its lists join the lists already
 * there (no value twice), any other term it sets replaces the old one. The suggestion is the
 * server's (`SuggestItem.filter`); the frontend only merges it.
 */
export function applySuggestion(base: LibraryFilter, add: LibraryFilter): LibraryFilter {
  const out: LibraryFilter = { ...base };
  for (const key of LIST_KEYS) {
    const fresh = add[key] ?? [];
    if (fresh.length === 0) continue;
    const kept = base[key] ?? [];
    out[key] = [...kept, ...fresh.filter((v) => !kept.includes(v))];
  }
  if (add.text !== null) out.text = add.text;
  if (add.album !== null) out.album = add.album;
  return out;
}
