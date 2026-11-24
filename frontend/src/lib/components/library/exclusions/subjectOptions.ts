/**
 * The choices of the rule form's pickers, each read from its own served list: the named people,
 * the object classes with their counts, the countries photos were taken in, the albums and the
 * holidays of the library's country. A subject the form was opened with (from a person's menu
 * or an object chip) is always among the choices, even when it is not on the first page.
 */
import { getFacets, getPlaces } from '$lib/api_libraryPlaces';
import { listAlbums } from '$lib/api_libraryCollections';
import { getHolidays } from '$lib/api_libraryExclusions';
import { PEOPLE_PAGE_LIMIT, getPeople, getPerson } from '$lib/api_libraryPeople';
import { formatCount } from '$lib/format/count';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

export interface Option {
  value: string;
  label: string;
}

/** A country place key is `country:<code>`; the code is what a place rule names. */
const COUNTRY_KEY = 'country:';
const CLASS_FACET_LIMIT = 100;

function withOpened(options: Option[], opened: Option | null): Option[] {
  return opened && !options.some((o) => o.value === opened.value)
    ? [opened, ...options]
    : options;
}

/** Named people by name; the person the form was opened for is added, named or not. */
export async function personOptions(openedId: string): Promise<Option[]> {
  const [page, opened] = await Promise.all([
    getPeople({
      include_hidden: false,
      named: true,
      sort: 'name',
      cursor: null,
      limit: PEOPLE_PAGE_LIMIT,
    }),
    openedId ? getPerson(openedId) : null,
  ]);
  return withOpened(
    page.people.map((p) => ({ value: p.person_id, label: p.name ?? 'Unnamed person' })),
    opened ? { value: opened.person_id, label: opened.name ?? 'Unnamed person' } : null,
  );
}

/** Object classes by their name, with how many photos each has. */
export async function classOptions(openedName: string): Promise<Option[]> {
  const res = await getFacets({
    ...NO_FILTER,
    fields: ['class_name'],
    limit: CLASS_FACET_LIMIT,
  });
  return withOpened(
    (res.fields.class_name ?? []).map((v) => ({
      value: v.value,
      label: `${v.label} (${formatCount(v.count)})`,
    })),
    openedName ? { value: openedName, label: openedName } : null,
  );
}

export async function countryOptions(): Promise<Option[]> {
  const res = await getPlaces({ level: 'country', parent: null, cursor: null });
  return res.places
    .filter((p) => p.key.startsWith(COUNTRY_KEY))
    .map((p) => ({ value: p.key.slice(COUNTRY_KEY.length), label: p.name }));
}

export async function albumOptions(): Promise<Option[]> {
  const res = await listAlbums(null);
  return res.albums.map((a) => ({ value: a.album_id, label: a.title }));
}

/** The holidays of this year as the server lists them; none while no country is set. */
export async function holidayOptions(openedName: string): Promise<Option[]> {
  const res = await getHolidays(new Date().getFullYear());
  const seen = new Set<string>();
  const options: Option[] = [];
  for (const h of res.holidays) {
    if (seen.has(h.name)) continue;
    seen.add(h.name);
    options.push({ value: h.name, label: h.name });
  }
  return withOpened(
    options,
    openedName ? { value: openedName, label: openedName } : null,
  );
}
