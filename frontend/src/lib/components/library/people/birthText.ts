import { plural } from '$lib/format/plural';
import type { BirthDate } from '$contracts/ts/libraryWire';

/** "12 March 2020, 3 years old" or "12 March": the served date and the served age. */
export function birthText(birth: BirthDate, ageYears: number | null | undefined): string {
  const month = new Intl.DateTimeFormat('en', { month: 'long' }).format(
    new Date(2000, birth.month - 1, 1),
  );
  const date = `${birth.day} ${month}${birth.year === null ? '' : ` ${birth.year}`}`;
  return ageYears == null ? date : `${date}, ${plural(ageYears, 'year')} old`;
}
